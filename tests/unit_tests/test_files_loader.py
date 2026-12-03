"""FoxNoseFilesLoader: page text, flags and page images of a files collection."""

from __future__ import annotations

import asyncio
import base64
import copy
import gzip
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from langchain_foxnose import FoxNoseFilesLoader
from langchain_foxnose.files import PAGE_IMAGE_MAX_BYTES, PAGE_IMAGE_TIMEOUT

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
FILE_TRUST = {
    "version": 1,
    "source": "end_user_upload",
    "upload": "9b1e",
    "verdict": "suspicious",
    "reasons": ["hidden_text"],
    "processing": "agent_ready",
    "redacted": [{"page": 1, "reason": "low_legibility", "boxes": [[0.1, 0.2, 0.3, 0.4]]}],
    "unreliable": [
        {"page": 2, "reason": "low_confidence", "scope": "line", "lines": [3], "boxes": []}
    ],
    "tainted_paths": ["file.original_filename", "content"],
}
RECORD = {
    "_sys": {"key": "inv-1", "folder": "attachments"},
    "data": {
        "file": {
            "uuid": "9b1e",
            "kind": "document",
            "page_count": 2,
            "mime_type": "application/pdf",
            "name": "March invoice",
            "original_filename": "invoice_march.pdf",
            "processing": "agent_ready",
            "trust": {"verdict": "suspicious", "reasons": ["hidden_text"]},
            "tainted_paths": ["file.original_filename", "content"],
        },
        "content": [{"page": 2, "text": "Total 40"}, {"page": 1, "text": "# Invoice"}],
        "content_flags": {},
        "trust": FILE_TRUST,
    },
}
STORAGE_ONLY = {
    "_sys": {"key": "zip-1", "folder": "attachments"},
    "data": {
        "file": {"uuid": "z", "processing": "storage_only", "name": "a.zip", "tainted_paths": []},
        "trust": {**FILE_TRUST, "processing": "storage_only", "tainted_paths": []},
    },
}
PLAIN = {"_sys": {"key": "p"}, "data": {"title": "not a file"}}


def _flux(pages: list[list[dict[str, Any]]], *, is_async: bool = False):
    client = AsyncMock() if is_async else MagicMock()
    responses = [
        {"results": results, "next": f"https://x/a?next=c{i}" if i < len(pages) - 1 else None}
        for i, results in enumerate(pages)
    ]
    client.list_resources.side_effect = responses
    return client


def _management(*, is_async: bool = False, **download: Any):
    download = {
        "url": "https://files.example/page.png?sig=secret",
        "expires_at": datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc),
        "kind": "page",
        "content_type": "image/png",
        **download,
    }
    client = AsyncMock() if is_async else MagicMock()
    client.get_file_page.return_value = SimpleNamespace(**download)
    return client


def test_one_document_per_page_in_page_order():
    loader = FoxNoseFilesLoader(client=_flux([[RECORD]]), collection_path="attachments")
    docs = loader.load()
    assert [d.page_content for d in docs] == ["# Invoice", "Total 40"]
    first = docs[0].metadata
    assert first["page"] == 1 and first["key"] == "inv-1" and first["folder"] == "attachments"
    assert first["page_count"] == 2 and first["kind"] == "document"
    assert first["name"] == "March invoice"
    assert first["original_filename"] == "invoice_march.pdf"
    assert first["verdict"] == "suspicious" and first["reasons"] == ["hidden_text"]
    assert first["untrusted"] is True
    assert first["untrusted_fields"] == ["content", "file"]
    assert first["redacted"] == [FILE_TRUST["redacted"][0]] and first["unreliable"] == []
    assert docs[1].metadata["unreliable"] == [FILE_TRUST["unreliable"][0]]
    assert "page_image_url" not in first


def test_a_file_block_under_the_collections_own_key_is_read():
    record = copy.deepcopy(RECORD)
    record["data"]["scan"] = record["data"].pop("file")
    record["data"]["trust"] = {
        **FILE_TRUST,
        "tainted_paths": ["scan.original_filename", "content"],
    }
    # another block with a file block's keys is not the upload's block
    record["data"]["avatar"] = {
        "uuid": "other",
        "processing": "agent_ready",
        "tainted_paths": [],
        "name": "Avatar",
    }
    docs = FoxNoseFilesLoader(client=_flux([[record]]), collection_path="a").load()
    assert [d.page_content for d in docs] == ["# Invoice", "Total 40"]
    first = docs[0].metadata
    assert first["name"] == "March invoice" and first["page_count"] == 2
    assert first["untrusted_fields"] == ["content", "scan"]


@pytest.mark.parametrize("first", ["decoy", "file", "bound", "bound-reversed"])
def test_text_needs_every_possible_block_agent_ready(first):
    # a block the upload names and a storage-only `file` beside it: either may be
    # the record's block, so no text, in either order
    record = copy.deepcopy(RECORD)
    block = record["data"].pop("file")
    decoy = {"uuid": block["uuid"], "processing": "agent_ready"}
    stored = {**block, "uuid": "z", "processing": "storage_only"}
    items = [("decoy", decoy), ("file", stored)]
    if first.startswith("bound"):
        # two objects the upload names, the storage-only one without tainted_paths
        stored = {"uuid": block["uuid"], "processing": "storage_only"}
        items = [("decoy", dict(block)), ("actual", stored)]
    if first in ("file", "bound-reversed"):
        items.reverse()
    content = record["data"].pop("content")
    record["data"] = {**dict(items), "content": content, **record["data"]}
    assert FoxNoseFilesLoader(client=_flux([[record]]), collection_path="a").load() == []


@pytest.mark.parametrize("key", ["redacted", "unreliable"])
@pytest.mark.parametrize("value", [1, "x", {"page": 1}, None])
def test_malformed_regions_yield_untrusted_documents(key, value):
    record = copy.deepcopy(RECORD)
    record["data"]["trust"] = {**FILE_TRUST, key: value}
    docs = FoxNoseFilesLoader(client=_flux([[record]]), collection_path="a").load()
    assert [d.page_content for d in docs] == ["# Invoice", "Total 40"]
    assert all(d.metadata["untrusted"] for d in docs)


def test_file_mode_joins_pages():
    loader = FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="attachments",
        mode="file",
        page_separator="\n---\n",
    )
    (doc,) = loader.load()
    assert doc.page_content == "# Invoice\n---\nTotal 40"
    assert doc.metadata["pages"] == [1, 2]
    assert len(doc.metadata["redacted"]) == 1 and len(doc.metadata["unreliable"]) == 1
    assert doc.metadata["untrusted"] is True


def test_the_valid_pages_of_a_content_list_with_invalid_entries_are_kept():
    record = copy.deepcopy(RECORD)
    record["data"]["content"] = [None, {"page": 1, "text": "valid"}, {"page": 2}, "x"]
    docs = FoxNoseFilesLoader(client=_flux([[record]]), collection_path="a").load()
    assert [(d.metadata["page"], d.page_content) for d in docs] == [(1, "valid")]


def test_storage_only_and_non_files_records_yield_nothing():
    loader = FoxNoseFilesLoader(client=_flux([[STORAGE_ONLY, PLAIN]]), collection_path="a")
    assert loader.load() == []


@pytest.mark.parametrize(
    "block_processing, trust_processing",
    [
        ("storage_only", "storage_only"),
        ("storage_only", "agent_ready"),
        ("agent_ready", "storage_only"),
        ("pending", "storage_only"),
        (None, "agent_ready"),
    ],
)
def test_stray_content_of_a_storage_only_file_yields_nothing(block_processing, trust_processing):
    # content is never delivered for a storage-only file, even if a response holds it
    record = copy.deepcopy(RECORD)
    if block_processing is None:
        del record["data"]["file"]["processing"]
    else:
        record["data"]["file"]["processing"] = block_processing
    record["data"]["trust"]["processing"] = trust_processing
    assert FoxNoseFilesLoader(client=_flux([[record]]), collection_path="a").load() == []


def test_malformed_trust_still_yields_untrusted_documents():
    record = copy.deepcopy(RECORD)
    record["data"]["trust"] = "broken"
    docs = FoxNoseFilesLoader(client=_flux([[record]]), collection_path="a").load()
    assert all(d.metadata["untrusted"] for d in docs)
    assert docs[0].metadata["untrusted_fields"] == sorted(record["data"])
    assert docs[0].metadata["redacted"] == []


def test_pages_through_all_results_and_stops_on_a_repeated_cursor():
    client = MagicMock()
    client.list_resources.side_effect = [
        {"results": [RECORD], "next": "https://x/a?next=c1"},
        {"results": [RECORD], "next": "https://x/a?next=c1"},
    ]
    loader = FoxNoseFilesLoader(client=client, collection_path="a", batch_size=7, params={"q": 1})
    assert len(loader.load()) == 4
    calls = client.list_resources.call_args_list
    assert calls[0].kwargs["params"] == {"q": 1, "limit": 7}
    assert calls[1].kwargs["params"] == {"q": 1, "limit": 7, "next": "c1"}
    assert len(calls) == 2


# -- page images --------------------------------------------------------------------


def test_link_images_add_url_and_iso_expiry():
    management = _management()
    loader = FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images="link",
        management_client=management,
        collection_key="mK8nP3tYvBcX",
    )
    docs = loader.load()
    assert docs[0].metadata["page_image_url"] == "https://files.example/page.png?sig=secret"
    assert docs[0].metadata["page_image_expires_at"] == "2026-12-01T10:05:00+00:00"
    assert [c.args for c in management.get_file_page.call_args_list] == [
        ("mK8nP3tYvBcX", "inv-1", 1),
        ("mK8nP3tYvBcX", "inv-1", 2),
    ]


def test_link_images_accept_a_mapping_response():
    management = MagicMock()
    management.get_file_page.return_value = {
        "url": "https://f/x.png",
        "kind": "page",
        "expiresAt": "2026-12-01",
    }
    loader = FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images="link",
        management_client=management,
        collection_key="k",
    )
    assert loader.load()[0].metadata["page_image_expires_at"] == "2026-12-01"


def _http(handler) -> httpx.Client:
    # follow_redirects=True: the loader must refuse redirects itself.
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def _data_loader(handler, **kwargs: Any) -> FoxNoseFilesLoader:
    return FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images="data",
        management_client=_management(),
        collection_key="k",
        http_client=_http(handler),
        **kwargs,
    )


def test_data_images_are_downloaded_as_base64():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, headers={"Content-Type": "image/PNG; x=1"}, content=PNG)

    docs = _data_loader(handler).load()
    assert base64.b64decode(docs[0].metadata["page_image"]) == PNG
    assert docs[0].metadata["page_image_mime_type"] == "image/png"
    assert "page_image_url" not in docs[0].metadata
    assert len(seen) == 2


@pytest.mark.parametrize(
    "response, message",
    [
        (httpx.Response(403, headers={"Content-Type": "image/png"}), "HTTP 403"),
        (httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<p>"), "image/png"),
        (httpx.Response(200, content=PNG), "image/png"),
        (httpx.Response(302, headers={"Location": "https://evil.example/x.png"}), "HTTP 302"),
        (
            httpx.Response(
                200,
                headers={"Content-Type": "image/png"},
                content=b"\x00" * (PAGE_IMAGE_MAX_BYTES + 1),
            ),
            "larger than",
        ),
    ],
    ids=["non-2xx", "wrong-type", "no-type", "redirect", "oversized"],
)
def test_data_image_download_failures_raise(response, message):
    with pytest.raises(ValueError, match=message):
        _data_loader(lambda request: response).load()


# 64 MiB of zeros gzip to about 64 KiB: decoded, it would pass the limit before a
# chunk could be counted.
BOMB = gzip.compress(b"\x00" * (64 * 1024 * 1024))


def _bomb(request: httpx.Request) -> httpx.Response:
    assert request.headers["Accept-Encoding"] == "identity"
    headers = {"Content-Type": "image/png", "Content-Encoding": "gzip"}
    return httpx.Response(200, headers=headers, content=BOMB)


def test_an_encoded_image_body_is_refused_before_it_is_decoded():
    with pytest.raises(ValueError, match="encoded body"):
        _data_loader(_bomb).load()


async def test_an_encoded_image_body_is_refused_before_it_is_decoded_async():
    loader = FoxNoseFilesLoader(
        async_client=_flux([[RECORD]], is_async=True),
        collection_path="a",
        page_images="data",
        async_management_client=_management(is_async=True),
        collection_key="k",
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(_bomb)),
    )
    with pytest.raises(ValueError, match="encoded body"):
        [doc async for doc in loader.alazy_load()]


def test_an_identity_encoded_image_body_is_read():
    def handler(request):
        headers = {"Content-Type": "image/png", "Content-Encoding": "Identity"}
        return httpx.Response(200, headers=headers, content=PNG)

    docs = _data_loader(handler).load()
    assert base64.b64decode(docs[0].metadata["page_image"]) == PNG


@pytest.mark.parametrize("page_images", ["link", "data"])
@pytest.mark.parametrize("content_type", ["text/html", "image/jpeg", 5, ""])
def test_a_page_link_that_is_not_png_is_refused(content_type, page_images):
    loader = FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images=page_images,
        management_client=_management(content_type=content_type),
        collection_key="k",
        http_client=_http(lambda request: pytest.fail("downloaded")),
    )
    with pytest.raises(ValueError, match="not image/png") as err:
        loader.load()
    assert "secret" not in str(err.value)


@pytest.mark.parametrize(
    "download",
    [
        {"url": "https://f/x.png", "kind": "page", "contentType": "image/PNG; charset=binary"},
        {"url": "https://f/x.png", "kind": "page", "content_type": None},
        {"url": "https://f/x.png", "kind": "page"},
    ],
    ids=["camel", "null", "absent"],
)
def test_a_png_or_untyped_page_link_is_accepted(download):
    management = MagicMock()
    management.get_file_page.return_value = download
    loader = FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images="link",
        management_client=management,
        collection_key="k",
    )
    assert loader.load()[0].metadata["page_image_url"] == "https://f/x.png"
    bad = {"url": download["url"], "kind": "page", "contentType": "text/html"}
    management.get_file_page.return_value = bad
    with pytest.raises(ValueError, match="not image/png"):
        FoxNoseFilesLoader(
            client=_flux([[RECORD]]),
            collection_path="a",
            page_images="link",
            management_client=management,
            collection_key="k",
        ).load()


@pytest.mark.parametrize("mode", ["link", "data"])
@pytest.mark.parametrize("kind", ["original", "safe_copy", None, "absent"])
def test_a_link_that_is_not_a_page_image_is_refused(mode, kind):
    download = {"url": "https://f/x.png?sig=secret", "content_type": "image/png"}
    if kind != "absent":
        download["kind"] = kind
    management = MagicMock()
    management.get_file_page.return_value = download
    loader = FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images=mode,
        management_client=management,
        collection_key="k",
        http_client=_http(lambda request: pytest.fail("downloaded")),
    )
    with pytest.raises(ValueError, match="not a page image") as err:
        loader.load()
    assert "secret" not in str(err.value)


def test_a_redirect_is_not_followed():
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://evil.example/x.png"})

    with pytest.raises(ValueError):
        _data_loader(handler).load()
    assert seen == ["files.example"]


async def test_async_load_with_images():
    flux = _flux([[RECORD]], is_async=True)
    management = _management(is_async=True)

    def handler(request):
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=PNG)

    loader = FoxNoseFilesLoader(
        async_client=flux,
        collection_path="a",
        page_images="data",
        async_management_client=management,
        collection_key="k",
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    docs = [doc async for doc in loader.alazy_load()]
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert base64.b64decode(docs[1].metadata["page_image"]) == PNG


async def test_async_oversized_image_raises():
    def handler(request):
        return httpx.Response(
            200, headers={"Content-Type": "image/png"}, content=b"\x00" * (PAGE_IMAGE_MAX_BYTES + 1)
        )

    loader = FoxNoseFilesLoader(
        async_client=_flux([[RECORD]], is_async=True),
        collection_path="a",
        page_images="data",
        async_management_client=_management(is_async=True),
        collection_key="k",
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ValueError, match="larger than"):
        [doc async for doc in loader.alazy_load()]


async def test_async_link_images():
    loader = FoxNoseFilesLoader(
        async_client=_flux([[RECORD]], is_async=True),
        collection_path="a",
        page_images="link",
        async_management_client=_management(is_async=True),
        collection_key="k",
    )
    docs = await loader.aload()
    assert docs[0].metadata["page_image_expires_at"] == "2026-12-01T10:05:00+00:00"


# -- configuration ------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"client": None}, "client"),
        ({"collection_path": ""}, "collection_path"),
        ({"mode": "doc"}, "mode"),
        ({"page_images": "base64"}, "page_images"),
        (
            {"page_images": "link", "mode": "file", "collection_key": "k", "management_client": 1},
            "mode='page'",
        ),
        ({"page_images": "link", "management_client": 1}, "collection_key"),
        ({"page_images": "data", "collection_key": "k"}, "management_client"),
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
        ({"params": {"limit": 5}}, "limit"),
        ({"params": {"next": "c"}}, "next"),
        ({"params": {"cursor": "c"}}, "cursor"),
    ],
)
def test_invalid_configuration(kwargs, message):
    base = {"client": MagicMock(), "collection_path": "a"}
    with pytest.raises(ValueError, match=message):
        FoxNoseFilesLoader(**{**base, **kwargs})


def test_sync_load_needs_the_sync_clients():
    with pytest.raises(ValueError, match="'client'"):
        FoxNoseFilesLoader(async_client=AsyncMock(), collection_path="a").load()
    loader = FoxNoseFilesLoader(
        client=MagicMock(),
        collection_path="a",
        page_images="link",
        async_management_client=AsyncMock(),
        collection_key="k",
    )
    with pytest.raises(ValueError, match="management_client"):
        loader.load()


async def test_async_load_needs_the_async_clients():
    with pytest.raises(ValueError, match="async_client"):
        await FoxNoseFilesLoader(client=MagicMock(), collection_path="a").aload()
    loader = FoxNoseFilesLoader(
        async_client=AsyncMock(),
        collection_path="a",
        page_images="link",
        management_client=MagicMock(),
        collection_key="k",
    )
    with pytest.raises(ValueError, match="async_management_client"):
        await loader.aload()


CREDENTIALS = {
    "headers": {"Authorization": "Bearer flux-key", "X-API-Key": "secret-key"},
    "cookies": {"session": "secret-cookie"},
    "auth": ("user", "secret-password"),
}


def _no_credentials(request: httpx.Request) -> httpx.Response:
    sent = {name.lower() for name in request.headers}
    assert not sent & {"authorization", "x-api-key", "cookie"}, sent
    assert "secret" not in str(request.headers)
    return httpx.Response(200, headers={"Content-Type": "image/png"}, content=PNG)


def test_a_given_clients_credentials_are_not_sent_with_a_download():
    loader = _data_loader(_no_credentials)
    loader.http_client = httpx.Client(transport=httpx.MockTransport(_no_credentials), **CREDENTIALS)
    assert base64.b64decode(loader.load()[0].metadata["page_image"]) == PNG


async def test_a_given_async_clients_credentials_are_not_sent_with_a_download():
    loader = FoxNoseFilesLoader(
        async_client=_flux([[RECORD]], is_async=True),
        collection_path="a",
        page_images="data",
        async_management_client=_management(is_async=True),
        collection_key="k",
        async_http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_no_credentials), **CREDENTIALS
        ),
    )
    docs = [doc async for doc in loader.alazy_load()]
    assert base64.b64decode(docs[0].metadata["page_image"]) == PNG


@pytest.mark.parametrize("sys_block", [{}, {"key": None}, {"key": 7}, {"key": ""}])
@pytest.mark.parametrize("page_images", ["link", "data"])
def test_a_record_without_a_key_gets_no_page_image(sys_block, page_images):
    record = {**RECORD, "_sys": sys_block}
    management = _management()
    loader = FoxNoseFilesLoader(
        client=_flux([[record]]),
        collection_path="a",
        page_images=page_images,
        management_client=management,
        collection_key="k",
        http_client=_http(lambda request: httpx.Response(500)),
    )
    with pytest.raises(ValueError, match=r"no _sys\.key"):
        loader.load()
    management.get_file_page.assert_not_called()


def test_an_oversized_content_length_is_refused_before_the_body_is_read():
    read = []

    def body():
        read.append(1)
        yield PNG

    def handler(request):
        headers = {"Content-Type": "image/png", "Content-Length": str(PAGE_IMAGE_MAX_BYTES + 1)}
        return httpx.Response(200, headers=headers, content=body())

    with pytest.raises(ValueError, match="larger than"):
        _data_loader(handler).load()
    assert read == []


def test_a_chunk_past_the_limit_is_refused_before_it_is_kept():
    import langchain_foxnose.files as files

    body = bytearray(PAGE_IMAGE_MAX_BYTES - 1)
    with pytest.raises(ValueError, match="larger than"):
        files._append(body, b"\x00" * 64 * 1024 * 1024)
    assert len(body) == PAGE_IMAGE_MAX_BYTES - 1
    files._append(body, b"\x00")
    assert len(body) == PAGE_IMAGE_MAX_BYTES


class _Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_a_slow_sync_download_stops_at_the_first_chunk_past_the_deadline(monkeypatch):
    import langchain_foxnose.files as files

    clock = _Clock()
    monkeypatch.setattr(files.time, "monotonic", clock)
    read = []

    def body():
        for i in range(5):
            # each chunk arrives 10 s after the last: the fourth is at 40 s
            clock.now += 10
            read.append(i)
            yield PNG[:8]

    def handler(request):
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=body())

    with pytest.raises(ValueError, match="longer than 30 s"):
        _data_loader(handler).load()
    assert read == [0, 1, 2, 3]


def test_a_sync_download_whose_headers_come_late_stops_before_the_body(monkeypatch):
    import langchain_foxnose.files as files

    clock = _Clock()
    monkeypatch.setattr(files.time, "monotonic", clock)
    read = []

    def body():
        read.append("body")
        yield PNG

    def handler(request):
        clock.now += PAGE_IMAGE_TIMEOUT + 1
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=body())

    with pytest.raises(ValueError, match="longer than 30 s"):
        _data_loader(handler).load()
    assert read == []


def test_a_sync_download_within_the_deadline_is_kept(monkeypatch):
    import langchain_foxnose.files as files

    clock = _Clock()
    monkeypatch.setattr(files.time, "monotonic", clock)

    def body():
        for i in range(0, len(PNG), 8):
            clock.now += 29 / len(PNG) * 8
            yield PNG[i : i + 8]

    def handler(request):
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=body())

    docs = _data_loader(handler).load()
    assert docs and all("page_image" in doc.metadata for doc in docs)


def test_a_given_client_without_a_timeout_still_gets_one_per_request():
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=PNG)

    loader = _data_loader(handler)
    loader.http_client = httpx.Client(transport=httpx.MockTransport(handler), timeout=None)
    loader.load()
    assert seen and all(
        timeout == dict.fromkeys(("connect", "read", "write", "pool"), PAGE_IMAGE_TIMEOUT)
        for timeout in seen
    )


async def test_a_stalled_async_download_hits_the_total_deadline(monkeypatch):
    import langchain_foxnose.files as files

    monkeypatch.setattr(files, "PAGE_IMAGE_TIMEOUT", 0.05)

    async def handler(request):
        await asyncio.sleep(30)  # never answers in time
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=PNG)

    loader = FoxNoseFilesLoader(
        async_client=_flux([[RECORD]], is_async=True),
        collection_path="a",
        page_images="data",
        async_management_client=_management(is_async=True),
        collection_key="k",
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=None),
    )
    started = time.monotonic()
    with pytest.raises(ValueError, match="longer than") as caught:
        await loader.aload()
    assert time.monotonic() - started < 5
    assert "sig=secret" not in str(caught.value)
    assert caught.value.__context__ is None


def test_an_owned_http_client_is_closed_and_a_given_one_is_not(monkeypatch):
    import langchain_foxnose.files as files

    made: list[httpx.Client] = []
    real = httpx.Client

    def factory(**kwargs):
        client = real(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, headers={"Content-Type": "image/png"}, content=PNG)
            ),
            **kwargs,
        )
        made.append(client)
        return client

    monkeypatch.setattr(files.httpx, "Client", factory)
    FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images="data",
        management_client=_management(),
        collection_key="k",
    ).load()
    assert len(made) == 1 and made[0].is_closed
    monkeypatch.undo()

    given = _http(lambda r: httpx.Response(200, headers={"Content-Type": "image/png"}, content=PNG))
    _data_loader_with = FoxNoseFilesLoader(
        client=_flux([[RECORD]]),
        collection_path="a",
        page_images="data",
        management_client=_management(),
        collection_key="k",
        http_client=given,
    )
    _data_loader_with.load()
    assert not given.is_closed


def test_explicit_null_reasons_fall_back_to_the_file_block():
    record = copy.deepcopy(RECORD)
    record["data"]["trust"]["reasons"] = None
    docs = FoxNoseFilesLoader(client=_flux([[record]]), collection_path="a").load()
    assert docs[0].metadata["reasons"] == ["hidden_text"]


def _leaks_url(error: BaseException) -> bool:
    seen = [error, error.__cause__, error.__context__]
    return any("sig=secret" in repr(e) + str(vars(e) if e else "") for e in seen if e) or (
        error.__cause__ is not None or error.__context__ is not None
    )


def test_a_failed_download_does_not_carry_the_signed_url():
    def handler(request):
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    with pytest.raises(ValueError, match=r"page image download failed \(ConnectError\)") as caught:
        _data_loader(handler).load()
    assert not _leaks_url(caught.value)


async def test_a_failed_async_download_does_not_carry_the_signed_url():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    loader = FoxNoseFilesLoader(
        async_client=_flux([[RECORD]], is_async=True),
        collection_path="a",
        page_images="data",
        async_management_client=_management(is_async=True),
        collection_key="k",
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ValueError, match=r"page image download failed \(ReadTimeout\)") as caught:
        [doc async for doc in loader.alazy_load()]
    assert not _leaks_url(caught.value)
