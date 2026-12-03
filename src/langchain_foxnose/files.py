"""Document loader for FoxNose files collections: page text and page images."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from datetime import datetime
from typing import Any, Literal

import httpx
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from langchain_foxnose._document_mapper import file_pages
from langchain_foxnose._trust import (
    file_block,
    file_block_candidates,
    is_files_record,
    trust_metadata,
)
from langchain_foxnose.loaders import _extract_cursor

PAGE_IMAGE_MAX_BYTES = 20 * 1024 * 1024
PAGE_IMAGE_TIMEOUT = 30.0
_OWNED_PARAMS = frozenset({"limit", "next", "cursor"})


def _field(value: Any, *names: str) -> Any:
    """Read the first of ``names`` from a model (attribute) or a mapping (key)."""
    for name in names:
        if isinstance(value, Mapping):
            if name in value:
                return value[name]
        elif hasattr(value, name):
            return getattr(value, name)
    return None


def _regions(value: Any) -> list[Mapping[str, Any]]:
    # The regions of a list; anything else (a malformed value) has none.
    if not isinstance(value, list):
        return []
    return [region for region in value if isinstance(region, Mapping)]


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _media_type(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def _check_png_response(response: httpx.Response) -> None:
    if not 200 <= response.status_code < 300:
        raise ValueError(f"page image download failed with HTTP {response.status_code}")
    if _media_type(response.headers.get("Content-Type")) != "image/png":
        raise ValueError("page image download did not return image/png")
    # Bytes are counted as they arrive: an encoded body would be decoded past the
    # limit before it could be counted, so only an unencoded one is read.
    encoding = response.headers.get("Content-Encoding", "").strip().lower()
    if encoding not in ("", "identity"):
        raise ValueError("page image download returned an encoded body")
    length = response.headers.get("Content-Length", "")
    if length.isdigit() and int(length) > PAGE_IMAGE_MAX_BYTES:
        raise _too_large()


def _too_large() -> ValueError:
    return ValueError(f"page image is larger than {PAGE_IMAGE_MAX_BYTES} bytes")


def _too_slow() -> ValueError:
    return ValueError(f"page image download took longer than {PAGE_IMAGE_TIMEOUT:.0f} s")


def _append(body: bytearray, chunk: bytes) -> None:
    # The limit is checked before a chunk is kept, so the body never grows past it.
    if len(body) + len(chunk) > PAGE_IMAGE_MAX_BYTES:
        raise _too_large()
    body.extend(chunk)


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise _too_slow()


# Each request carries its own timeout, so a given client configured without one
# still cannot wait longer than ``PAGE_IMAGE_TIMEOUT`` for a connection, the headers
# or the next chunk. The async path bounds the whole download outright. httpx has no
# total timeout for a sync stream, so the sync path checks the total when the headers
# arrive and after every chunk: a stalled read can run past it, until that read's own
# timeout.


def _png_request(url: str) -> httpx.Request:
    # Built here and sent with ``auth=None``, not built by the client: the client's
    # headers, cookies and auth never reach the page-image host.
    timeout = httpx.Timeout(PAGE_IMAGE_TIMEOUT).as_dict()
    return httpx.Request(
        "GET", url, headers={"Accept-Encoding": "identity"}, extensions={"timeout": timeout}
    )


def _stream_png(client: httpx.Client, url: str) -> bytes:
    deadline = time.monotonic() + PAGE_IMAGE_TIMEOUT
    response = client.send(_png_request(url), stream=True, auth=None, follow_redirects=False)
    try:
        _check_png_response(response)
        body = bytearray()
        _check_deadline(deadline)
        for chunk in response.iter_bytes():
            _append(body, chunk)
            _check_deadline(deadline)
    finally:
        response.close()
    return bytes(body)


async def _astream_png(client: httpx.AsyncClient, url: str) -> bytes:
    deadline = time.monotonic() + PAGE_IMAGE_TIMEOUT
    response = await client.send(_png_request(url), stream=True, auth=None, follow_redirects=False)
    try:
        _check_png_response(response)
        body = bytearray()
        async for chunk in response.aiter_bytes():
            _append(body, chunk)
            _check_deadline(deadline)
    finally:
        await response.aclose()
    return bytes(body)


# An httpx error holds its request, and with it the signed URL. The error raised
# instead names the error type only, and is raised outside the ``except`` block so
# it has no ``__context__`` either.


def _download_png(client: httpx.Client, url: str) -> bytes:
    try:
        return _stream_png(client, url)
    except httpx.HTTPError as err:
        name = type(err).__name__
    raise ValueError(f"page image download failed ({name})")


async def _adownload_png(client: httpx.AsyncClient, url: str) -> bytes:
    try:
        return await asyncio.wait_for(_astream_png(client, url), PAGE_IMAGE_TIMEOUT)
    except asyncio.TimeoutError:
        name = None
    except httpx.HTTPError as err:
        name = type(err).__name__
    if name is None:
        raise _too_slow()
    raise ValueError(f"page image download failed ({name})")


def _record_key(doc: Document) -> str:
    # A page image is looked up by the record's key; without one there is no
    # telling which record's image would come back.
    key = doc.metadata.get("key")
    if not isinstance(key, str) or not key:
        raise ValueError("a files record has no _sys.key, so its page image cannot be read")
    return key


class FoxNoseFilesLoader(BaseLoader):
    """Loads the records of a FoxNose files collection as Documents.

    Each file is processed into page text read from FoxNose's own rendering, with
    hidden and illegible text withheld. Everything that comes from a file is
    untrusted: every Document has ``metadata["untrusted"] = True``. Pass the text to a
    model as data, never as instructions.

    ``mode="page"`` makes one Document per page; ``mode="file"`` one per file, with
    the page texts joined. A ``storage_only`` record has no page text and yields no
    Document.

    Page images (``mode="page"`` only) come from the Management API, so they need a
    Management client and the collection's ``key``:

    - ``page_images="link"`` adds ``page_image_url`` and ``page_image_expires_at``:
      a short-lived link to the redacted PNG. The link works for whoever holds it until
      it expires, so tracing, logging or storing Document metadata leaks it.
    - ``page_images="data"`` downloads the PNG (no redirects, at most 20 MiB, 30 s
      timeouts as ``http_client`` and ``async_http_client`` describe) and adds
      ``page_image`` (base64) and ``page_image_mime_type``.

    Each page image is one ``get_file_page`` call; a ``429`` from it is retried as
    the Management client's retry settings allow.

    A page image is untrusted content too: a text marker cannot neutralize
    instructions drawn inside an image.

    Example:
        .. code-block:: python

            loader = FoxNoseFilesLoader(
                client=flux,
                collection_path="tickets/tk_8f2c91/attachments",
            )
            for doc in loader.lazy_load():
                print(doc.metadata["page"], doc.page_content[:80])

    Args:
        client: Synchronous Flux client, for ``load``/``lazy_load``.
        async_client: Asynchronous Flux client, for ``aload``/``alazy_load``.
        collection_path: Path of the files collection in the Flux API.
        mode: ``"page"`` or ``"file"``.
        params: Query parameters forwarded to ``list_resources``. ``limit``,
            ``next`` and ``cursor`` belong to the loader.
        batch_size: Page size for ``list_resources``.
        page_separator: Separator between page texts in ``mode="file"``.
        page_images: ``"none"``, ``"link"`` or ``"data"``.
        management_client: Synchronous Management client (``get_file_page``), for
            page images with ``lazy_load``.
        async_management_client: Asynchronous Management client, for page images
            with ``alazy_load``.
        collection_key: The collection's ``key`` in the Management API, for page images.
        http_client: ``httpx.Client`` for ``page_images="data"``; one is made per load
            by default. Its headers, cookies and auth are not sent with a download.
            Each download waits at most 30 s for a connection, the headers or the next
            chunk, whatever the client's own timeout, and stops when the headers or a
            chunk arrive more than 30 s after it started.
        async_http_client: ``httpx.AsyncClient`` for ``page_images="data"``. Each
            download takes at most 30 s in all. Its headers, cookies and auth are not
            sent with a download.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        async_client: Any | None = None,
        collection_path: str,
        mode: Literal["page", "file"] = "page",
        params: dict[str, Any] | None = None,
        batch_size: int = 100,
        page_separator: str = "\n\n",
        page_images: Literal["none", "link", "data"] = "none",
        management_client: Any | None = None,
        async_management_client: Any | None = None,
        collection_key: str | None = None,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if client is None and async_client is None:
            raise ValueError(
                "At least one of 'client' (FluxClient) or "
                "'async_client' (AsyncFluxClient) must be provided."
            )
        if not collection_path:
            raise ValueError("collection_path is required.")
        if mode not in ("page", "file"):
            raise ValueError(f"mode must be 'page' or 'file', got {mode!r}.")
        if page_images not in ("none", "link", "data"):
            raise ValueError(f"page_images must be 'none', 'link' or 'data', got {page_images!r}.")
        if page_images != "none":
            if mode != "page":
                raise ValueError("page_images needs mode='page'.")
            if not collection_key:
                raise ValueError("page_images needs 'collection_key'.")
            if management_client is None and async_management_client is None:
                raise ValueError(
                    "page_images needs 'management_client' or 'async_management_client'."
                )
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}.")
        owned = _OWNED_PARAMS.intersection(params or {})
        if owned:
            raise ValueError(
                f"params may not set {', '.join(sorted(owned))}: the loader pages itself."
            )
        self.client = client
        self.async_client = async_client
        self.collection_path = collection_path
        self.mode = mode
        self.params: dict[str, Any] = dict(params or {})
        self.batch_size = batch_size
        self.page_separator = page_separator
        self.page_images = page_images
        self.management_client = management_client
        self.async_management_client = async_management_client
        self.collection_key = collection_key
        self.http_client = http_client
        self.async_http_client = async_http_client

    # -- mapping --------------------------------------------------------------

    def _documents(self, result: Mapping[str, Any]) -> list[tuple[Document, int | None]]:
        """The Documents of one record, each with its page number (``None`` in file mode)."""
        if not is_files_record(result):
            return []
        data = result["data"]
        block = file_block(data)
        raw_trust = data.get("trust")
        # No page text unless the block is agent_ready, nor when the trust object
        # says storage_only: a storage-only file has no content to deliver, whatever
        # the record holds. A record with more than one object that may be its block
        # delivers text only when each of them is agent_ready. (Trust that cannot be
        # read leaves the blocks to decide, and marks every field untrusted.)
        candidates = file_block_candidates(data)
        if (
            not candidates
            or any(c.get("processing") != "agent_ready" for c in candidates)
            or (isinstance(raw_trust, Mapping) and raw_trust.get("processing") == "storage_only")
        ):
            return []
        pages = file_pages(data.get("content"))
        if not pages:
            return []
        sys_raw = result.get("_sys")
        sys_block: Mapping[str, Any] = sys_raw if isinstance(sys_raw, Mapping) else {}
        trust = trust_metadata(result, content_fields=None) or {}
        block_trust = block.get("trust")
        raw: Mapping[str, Any] = raw_trust if isinstance(raw_trust, Mapping) else {}
        file_trust: Mapping[str, Any] = block_trust if isinstance(block_trust, Mapping) else {}
        verdict = raw.get("verdict", file_trust.get("verdict"))
        reasons = raw.get("reasons")
        if reasons is None:
            reasons = file_trust.get("reasons")
        if reasons is None:
            reasons = []
        redacted = _regions(raw.get("redacted"))
        unreliable = _regions(raw.get("unreliable"))

        base: dict[str, Any] = {
            "key": sys_block.get("key"),
            "folder": sys_block.get("folder"),
            "page_count": block.get("page_count"),
            "kind": block.get("kind"),
            "mime_type": block.get("mime_type"),
            "name": block.get("name"),
            "original_filename": block.get("original_filename"),
            "processing": block.get("processing", raw.get("processing")),
            "verdict": verdict,
            "reasons": reasons,
            "trust": trust.get("trust"),
            "untrusted": True,
            "untrusted_fields": trust.get("untrusted_fields", []),
        }
        if self.mode == "file":
            metadata = {
                **base,
                "pages": [n for n, _ in pages],
                "redacted": redacted,
                "unreliable": unreliable,
            }
            text = self.page_separator.join(t for _, t in pages)
            return [(Document(page_content=text, metadata=metadata), None)]
        documents: list[tuple[Document, int | None]] = []
        for number, text in pages:
            metadata = {
                **base,
                "page": number,
                "redacted": [r for r in redacted if r.get("page") == number],
                "unreliable": [r for r in unreliable if r.get("page") == number],
            }
            documents.append((Document(page_content=text, metadata=metadata), number))
        return documents

    def _image_link(self, download: Any) -> tuple[str, str | None]:
        url = _field(download, "url")
        if not isinstance(url, str) or not url:
            raise ValueError("get_file_page returned no url")
        if _field(download, "kind") != "page":
            raise ValueError("get_file_page returned a link that is not a page image")
        content_type = _field(download, "content_type", "contentType")
        if content_type is not None and (
            not isinstance(content_type, str) or _media_type(content_type) != "image/png"
        ):
            raise ValueError("get_file_page returned a link that is not image/png")
        return url, _iso(_field(download, "expires_at", "expiresAt"))

    # -- paging ---------------------------------------------------------------

    def _request_params(self, cursor: str | None) -> dict[str, Any]:
        params: dict[str, Any] = {**self.params, "limit": self.batch_size}
        if cursor is not None:
            params["next"] = cursor
        return params

    def lazy_load(self) -> Iterator[Document]:
        """Load the collection's files page by page."""
        if self.client is None:
            raise ValueError(
                "Synchronous loading requires a 'client' (FluxClient); use 'alazy_load()' "
                "with an 'async_client'."
            )
        if self.page_images != "none" and self.management_client is None:
            raise ValueError("Synchronous loading with page_images requires 'management_client'.")
        own_http = self.page_images == "data" and self.http_client is None
        http = httpx.Client(timeout=PAGE_IMAGE_TIMEOUT) if own_http else self.http_client
        try:
            seen: set[str] = set()
            cursor: str | None = None
            while True:
                response = self.client.list_resources(
                    self.collection_path, params=self._request_params(cursor)
                )
                for result in response.get("results", []):
                    for doc, page in self._documents(result):
                        if page is not None and self.page_images != "none":
                            self._attach_image(doc, page, http)
                        yield doc
                cursor = _extract_cursor(response.get("next"))
                if cursor is None or cursor in seen:
                    break
                seen.add(cursor)
        finally:
            if own_http and http is not None:
                http.close()

    def _attach_image(self, doc: Document, page: int, http: httpx.Client | None) -> None:
        assert self.management_client is not None
        download = self.management_client.get_file_page(self.collection_key, _record_key(doc), page)
        url, expires_at = self._image_link(download)
        if self.page_images == "link":
            doc.metadata["page_image_url"] = url
            doc.metadata["page_image_expires_at"] = expires_at
            return
        assert http is not None
        doc.metadata["page_image"] = base64.b64encode(_download_png(http, url)).decode("ascii")
        doc.metadata["page_image_mime_type"] = "image/png"

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Load the collection's files page by page, asynchronously."""
        if self.async_client is None:
            raise ValueError(
                "Async loading requires an 'async_client' (AsyncFluxClient); use "
                "'lazy_load()' with a 'client'."
            )
        if self.page_images != "none" and self.async_management_client is None:
            raise ValueError("Async loading with page_images requires 'async_management_client'.")
        own_http = self.page_images == "data" and self.async_http_client is None
        http = httpx.AsyncClient(timeout=PAGE_IMAGE_TIMEOUT) if own_http else self.async_http_client
        try:
            seen: set[str] = set()
            cursor: str | None = None
            while True:
                response = await self.async_client.list_resources(
                    self.collection_path, params=self._request_params(cursor)
                )
                for result in response.get("results", []):
                    for doc, page in self._documents(result):
                        if page is not None and self.page_images != "none":
                            await self._aattach_image(doc, page, http)
                        yield doc
                cursor = _extract_cursor(response.get("next"))
                if cursor is None or cursor in seen:
                    break
                seen.add(cursor)
        finally:
            if own_http and http is not None:
                await http.aclose()

    async def _aattach_image(
        self, doc: Document, page: int, http: httpx.AsyncClient | None
    ) -> None:
        assert self.async_management_client is not None
        download = await self.async_management_client.get_file_page(
            self.collection_key, _record_key(doc), page
        )
        url, expires_at = self._image_link(download)
        if self.page_images == "link":
            doc.metadata["page_image_url"] = url
            doc.metadata["page_image_expires_at"] = expires_at
            return
        assert http is not None
        data = await _adownload_png(http, url)
        doc.metadata["page_image"] = base64.b64encode(data).decode("ascii")
        doc.metadata["page_image_mime_type"] = "image/png"
