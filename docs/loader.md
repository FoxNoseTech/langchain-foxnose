# Document Loader

`FoxNoseLoader` is a LangChain `BaseLoader` that iterates over all resources in a FoxNose collection using cursor-based pagination.

Use it when you need to **bulk-load** every document in a folder — for example to seed a local vector store, build an index, or run batch processing.

## Quick Start

```python
from foxnose_sdk.flux import FluxClient
from foxnose_sdk.auth import SimpleKeyAuth
from langchain_foxnose import FoxNoseLoader

client = FluxClient(
    base_url="https://<env_key>.fxns.io",
    api_prefix="my_api",
    auth=SimpleKeyAuth("YOUR_PUBLIC_KEY", "YOUR_SECRET_KEY"),
)

loader = FoxNoseLoader(
    client=client,
    collection_path="knowledge-base",
    page_content_field="body",
)

docs = loader.load()  # loads all documents
```

## Lazy Loading

For large folders, use `lazy_load()` to stream documents without holding everything in memory:

```python
for doc in loader.lazy_load():
    print(doc.metadata["key"], doc.page_content[:100])
```

## Async Loading

```python
from foxnose_sdk.flux import AsyncFluxClient

async_client = AsyncFluxClient(
    base_url="https://<env_key>.fxns.io",
    api_prefix="my_api",
    auth=SimpleKeyAuth("YOUR_PUBLIC_KEY", "YOUR_SECRET_KEY"),
)

loader = FoxNoseLoader(
    async_client=async_client,
    collection_path="knowledge-base",
    page_content_field="body",
)

async for doc in loader.alazy_load():
    print(doc.metadata["key"])
```

## Filtering & Sorting

Pass query parameters via `params` to filter or sort results:

```python
loader = FoxNoseLoader(
    client=client,
    collection_path="articles",
    page_content_field="body",
    params={
        "where": {"status__eq": "published"},
        "sort": "-created_at",
    },
)
```

## Pagination

The loader automatically handles cursor-based pagination. Control the page size with `batch_size`:

```python
loader = FoxNoseLoader(
    client=client,
    collection_path="articles",
    page_content_field="body",
    batch_size=50,  # fetch 50 resources per page (default: 100)
)
```

## Content Mapping

Content mapping works the same way as in `FoxNoseRetriever`. See [Configuration](configuration.md) for details.

| Strategy | Parameter | Description |
|----------|-----------|-------------|
| Single field | `page_content_field` | One `data` field becomes `page_content` |
| Multi field | `page_content_fields` | Multiple fields concatenated with `page_content_separator` |
| Custom mapper | `page_content_mapper` | Callable `(result_dict) -> str` for full control |

## Metadata

| Parameter | Description |
|-----------|-------------|
| `metadata_fields` | Whitelist of `data` fields to include |
| `exclude_metadata_fields` | Blacklist of `data` fields to exclude |
| `include_sys_metadata` | Include `_sys` fields (default: `True`) |

## Limiting Response Size

`truncate_text` caps the length of every `text`-typed field in the response,
server-side:

```python
loader = FoxNoseLoader(
    client=client,
    collection_path="knowledge-base",
    page_content_field="body",
    truncate_text=500,
)
```

`params` is a raw query-string passthrough to `list_resources`, so
`params={"truncate_text": 500}` also works and always has. Prefer the
dedicated argument, and never set both — that raises. Must be >= 1.

!!! note "The retriever's contract is stricter"

    On `FoxNoseRetriever`, `search_kwargs` is a request-*body* passthrough, so
    `truncate_text` there is rejected outright and the dedicated parameter is
    the only way — see
    [Retriever](retriever.md#limiting-response-size).

## API Reference

::: langchain_foxnose.loaders.FoxNoseLoader

## Trust metadata

A record carries trust metadata when its collection's guardrails mode is
`provenance` or `screened` and the Flux API's `trust_delivery` is `metadata`, and
every record of a files collection carries it. Its Documents get `trust`,
`untrusted_fields` and `untrusted`; see the [README](https://github.com/FoxNoseTech/langchain-foxnose#trust-and-untrusted-content).
`include_trust_metadata=False` leaves them out, and `require_trust_metadata=True`
treats a record without trust metadata as untrusted.

## Files collections

`FoxNoseFilesLoader` makes one Document per page of each file (or per file with
`mode="file"`), with the page text, `verdict`, `reasons`, and the page's `redacted`
and `unreliable` regions. Every Document is untrusted.

```python
from langchain_foxnose import FoxNoseFilesLoader

loader = FoxNoseFilesLoader(client=flux, collection_path="attachments")
docs = loader.load()
```

Page images come from the Management API: pass `page_images="link"` (a short-lived
link in `page_image_url`) or `page_images="data"` (the PNG, base64, in `page_image`),
with `management_client` (or `async_management_client`) and `collection_key`. A
storage-only record (its file block's or its trust object's `processing` is not
`agent_ready`) yields no Document, even if the response holds page text, and so
does a record with another object that may be its file block and is not
`agent_ready`.

::: langchain_foxnose.FoxNoseFilesLoader
