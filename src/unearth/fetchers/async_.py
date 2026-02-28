from __future__ import annotations

import email.utils
import hashlib
import ipaddress
import logging
import mimetypes
import os
from typing import TYPE_CHECKING, Iterable, Mapping

import httpx
from httpx._config import DEFAULT_LIMITS

from unearth.collector import (
    IndexPage,
    LinkCollectError,
    parse_html_page,
    parse_json_response,
)
from unearth.link import Link
from unearth.utils import is_archive_file, parse_netloc

if TYPE_CHECKING:
    import ssl
    from pathlib import Path
    from typing import Any

    from httpx._types import CertTypes, TimeoutTypes

    from unearth.evaluator import Package

    VerifyTypes = ssl.SSLContext | bool | str

logger = logging.getLogger(__name__)


def is_absolute_url(self) -> bool:
    return self._uri_reference.scheme or self._uri_reference.host


httpx.URL.is_absolute_url = property(is_absolute_url)  # type: ignore[assignment]


class AsyncLocalFSTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        link = Link(str(request.url))
        path: Path = link.file_path
        if request.method != "GET":
            return httpx.Response(status_code=405)

        try:
            stats = os.stat(path)
        except OSError as exc:
            return httpx.Response(status_code=404, text=f"{type(exc).__name__}: {exc}")

        modified = email.utils.formatdate(stats.st_mtime, usegmt=True)
        content_type = mimetypes.guess_type(path)[0] or "text/plain"
        headers = {
            "Content-Type": content_type,
            "Content-Length": str(stats.st_size),
            "Last-Modified": modified,
        }
        return httpx.Response(
            status_code=200, headers=headers, content=path.read_bytes()
        )


class AsyncPyPIClient(httpx.AsyncClient):
    def __init__(
        self,
        *,
        trusted_hosts: Iterable[str] = (),
        verify: VerifyTypes = True,
        cert: CertTypes | None = None,
        http1: bool = True,
        http2: bool = False,
        limits: httpx.Limits = DEFAULT_LIMITS,
        trust_env: bool = True,
        timeout: TimeoutTypes = 10.0,
        **kwargs: Any,
    ) -> None:
        self._trusted_host_ports: set[tuple[str, int | None]] = set()
        insecure_transport = httpx.AsyncHTTPTransport(
            verify=False,
            cert=cert,
            http1=http1,
            http2=http2,
            limits=limits,
            trust_env=trust_env,
        )

        mounts: dict[str, httpx.AsyncBaseTransport] = {
            "file://": AsyncLocalFSTransport()
        }
        for host in trusted_hosts:
            hostname, port = parse_netloc(host)
            self._trusted_host_ports.add((hostname, port))
            mounts[f"all://{host}"] = insecure_transport

        mounts.update(kwargs.pop("mounts", {}))

        super().__init__(
            verify=verify,
            cert=cert,
            http1=http1,
            http2=http2,
            limits=limits,
            trust_env=trust_env,
            timeout=timeout,
            mounts=mounts,
            **kwargs,
        )

    def iter_secure_origins(self) -> Iterable[tuple[str, str, str]]:
        from unearth.fetchers import DEFAULT_SECURE_ORIGINS

        yield from DEFAULT_SECURE_ORIGINS
        for host, port in self._trusted_host_ports:
            yield ("*", host, "*" if port is None else str(port))


def _compare_origin_part(allowed: str, actual: str) -> bool:
    return allowed == "*" or allowed == actual


def is_secure_origin(session: AsyncPyPIClient, location: Link) -> bool:
    _, _, scheme = location.parsed.scheme.rpartition("+")
    host, port = location.parsed.hostname or "", location.parsed.port
    for secure_scheme, secure_host, secure_port in session.iter_secure_origins():
        if not _compare_origin_part(secure_scheme, scheme):
            continue
        try:
            addr = ipaddress.ip_address(host)
            network = ipaddress.ip_network(secure_host)
        except ValueError:
            if not _compare_origin_part(secure_host, host):
                continue
        else:
            if addr not in network:
                continue

        if not _compare_origin_part(secure_port, "*" if port is None else str(port)):
            continue
        return True

    logger.warning(
        "Skipping %s for not being trusted, please add it to `trusted_hosts` list",
        location.redacted,
    )
    return False


def _check_for_status(resp: httpx.Response) -> None:
    reason = resp.reason_phrase
    if 400 <= resp.status_code < 500:
        raise LinkCollectError(f"Client Error({resp.status_code}): {reason}")
    if 500 <= resp.status_code < 600:
        raise LinkCollectError(f"Server Error({resp.status_code}): {reason}")


def _ensure_index_content_type(resp: httpx.Response) -> None:
    content_type = resp.headers.get("Content-Type", "Unknown")
    content_type_l = content_type.lower()
    supported_content_types = (
        "text/html",
        "application/vnd.pypi.simple.v1+html",
        "application/vnd.pypi.simple.v1+json",
    )
    if content_type_l.startswith(supported_content_types):
        return
    raise LinkCollectError(
        f"Content-Type unsupported: {content_type}. "
        f"The only supported are {', '.join(supported_content_types)}."
    )


async def _ensure_index_response(session: AsyncPyPIClient, location: Link) -> None:
    if location.parsed.scheme not in {"http", "https"}:
        raise LinkCollectError(
            "NotHTTP: the file looks like an archive but its content-type "
            "cannot be checked by a HEAD request."
        )

    resp = await session.head(location.url)
    _check_for_status(resp)
    _ensure_index_content_type(resp)


async def fetch_page(
    session: AsyncPyPIClient,
    location: Link,
    headers: Mapping[str, str] | None = None,
) -> IndexPage:
    if location.is_vcs:
        raise LinkCollectError("It is a VCS link.")

    if is_archive_file(location.filename):
        await _ensure_index_response(session, location)

    resp = await session.get(
        location.normalized,
        headers={
            "Accept": ", ".join(
                [
                    "application/vnd.pypi.simple.v1+json",
                    "application/vnd.pypi.simple.v1+html; q=0.1",
                    "text/html; q=0.01",
                ]
            ),
            **(headers or {}),
        },
    )
    _check_for_status(resp)
    _ensure_index_content_type(resp)

    return IndexPage(
        Link(str(resp.url)),
        resp.content,
        resp.encoding,
        resp.headers["Content-Type"],
    )


def _is_html_file(file_url: str) -> bool:
    return mimetypes.guess_type(file_url, strict=False)[0] == "text/html"


async def _collect_links_from_index(
    session: AsyncPyPIClient,
    location: Link,
    headers: Mapping[str, str] | None = None,
) -> list[Link]:
    if not is_secure_origin(session, location):
        return []

    try:
        page = await fetch_page(session, location, headers)
    except LinkCollectError as e:
        logger.warning("Failed to collect links from %s: %s", location.redacted, e)
        return []

    content_type_l = page.content_type.lower()
    if content_type_l.startswith("application/vnd.pypi.simple.v1+json"):
        return list(parse_json_response(page))
    return list(parse_html_page(page))


async def collect_links_from_location_async(
    session: AsyncPyPIClient,
    location: Link,
    expand: bool = False,
    headers: Mapping[str, str] | None = None,
) -> list[Link]:
    logger.debug("Collecting links from %s", location.redacted)

    if location.is_file:
        path = location.file_path
        if path.is_dir():
            if expand:
                links: list[Link] = []
                for child in path.iterdir():
                    file_url = child.as_uri()
                    if _is_html_file(file_url):
                        links.extend(
                            await _collect_links_from_index(
                                session, Link(file_url), headers
                            )
                        )
                    else:
                        links.append(Link(file_url))
                return links

            index_html = Link(path.joinpath("index.html").as_uri())
            return await _collect_links_from_index(session, index_html, headers)

        if _is_html_file(str(path)):
            return await _collect_links_from_index(session, location, headers)
        return [location]

    links: list[Link] = []
    if is_secure_origin(session, location) and not location.is_vcs:
        links.append(location)
    links.extend(await _collect_links_from_index(session, location, headers))
    return links


async def validate_hashes_async(
    package: Package,
    hashes: dict[str, list[str]],
    session: AsyncPyPIClient,
) -> bool:
    if not hashes:
        return True

    link = package.link
    link_hashes = link.hash_option
    if link_hashes:
        for hash_name, allowed_hashes in hashes.items():
            if hash_name in link_hashes:
                return link_hashes[hash_name][0] in allowed_hashes

    hash_name, allowed_hashes = next(iter(hashes.items()))
    hasher = hashlib.new(hash_name)
    async with session.stream("GET", link.normalized) as resp:
        async for chunk in resp.aiter_bytes(chunk_size=1024 * 8):
            hasher.update(chunk)

    digest = hasher.hexdigest()
    if not link.hashes:
        link.hashes = {}
    link.hashes[hash_name] = digest
    return digest in allowed_hashes
