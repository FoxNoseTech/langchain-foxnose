# langchain-foxnose

[![PyPI version](https://img.shields.io/pypi/v/langchain-foxnose.svg)](https://pypi.org/project/langchain-foxnose/)
[![Python](https://img.shields.io/pypi/pyversions/langchain-foxnose.svg)](https://pypi.org/project/langchain-foxnose/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/FoxNoseTech/langchain-foxnose/actions/workflows/ci.yml/badge.svg)](https://github.com/FoxNoseTech/langchain-foxnose/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/FoxNoseTech/langchain-foxnose/branch/main/graph/badge.svg)](https://codecov.io/gh/FoxNoseTech/langchain-foxnose)
[![Docs](https://img.shields.io/badge/docs-langchain--foxnose.readthedocs.io-blue)](https://langchain-foxnose.readthedocs.io/)

[FoxNose](https://foxnose.net?utm_source=github&utm_medium=repository&utm_campaign=langchain-foxnose) is a hosted database your AI agent reads from and writes to over REST and MCP. It checks what your users and other agents put into it for threats before your agent reads it.

This package is the LangChain integration.

- **`FoxNoseRetriever`** — query-based retrieval for RAG pipelines
- **`FoxNoseLoader`** — bulk document loading with cursor-based pagination
- **`create_foxnose_tool`** — search tool for LLM agents
- **`FoxNoseStore`** — LangGraph long-term memory in a FoxNose collection

## Installation

```bash
pip install langchain-foxnose
```

Requires Python 3.10+, `foxnose-sdk>=0.10.0`, and `langchain-core>=1.0`.

## Quick Start

```python
from foxnose_sdk.flux import FluxClient
from foxnose_sdk.auth import SimpleKeyAuth
from langchain_foxnose import FoxNoseRetriever

# Create a FoxNose Flux client
client = FluxClient(
    base_url="https://<env_key>.fxns.io",
    api_prefix="my_api",
    auth=SimpleKeyAuth("YOUR_PUBLIC_KEY", "YOUR_SECRET_KEY"),
)

# Create the retriever
retriever = FoxNoseRetriever(
    client=client,
    collection_path="knowledge-base",
    page_content_field="body",
    search_mode="hybrid",
    top_k=5,
)

# Use it
docs = retriever.invoke("How do I reset my password?")
for doc in docs:
    print(doc.page_content)
    print(doc.metadata)
```

> **Note (0.4.0):** The `folder_path` kwarg on `FoxNoseRetriever`, `FoxNoseLoader`,
> and `create_foxnose_tool` is deprecated in favor of `collection_path`. The
> legacy kwarg still works but emits a `DeprecationWarning`; it will be removed
> in 1.0. Requires `foxnose-sdk>=0.8.1`.

## Features

- **All search modes**: text, vector, hybrid, and vector-boosted search
- **Custom embeddings**: bring your own LangChain `Embeddings` model or pre-computed vectors
- **Bulk document loading**: cursor-based pagination with lazy loading for large collections
- **Document writing**: publish `Document` objects into a collection with external-id deduplication
- **Agent-ready search tool**: wrap any retriever as a tool for LLM agents
- **Flexible content mapping**: single field, multiple fields, or custom mapper function
- **Metadata control**: whitelist, blacklist, or include system metadata
- **Native async**: uses `AsyncFluxClient` for true async when available
- **Structured filtering**: pass FoxNose `where` filters for precise retrieval
- **Server-side truncation**: cap `text` field length with `truncate_text` instead of shipping whole documents
- **Full configuration**: search fields, thresholds, hybrid weights, sort, and more

## Search Modes

```python
# Pure vector (semantic) search
retriever = FoxNoseRetriever(
    client=client,
    collection_path="articles",
    page_content_field="body",
    search_mode="vector",
)

# Hybrid search (text + vector)
retriever = FoxNoseRetriever(
    client=client,
    collection_path="articles",
    page_content_field="body",
    search_mode="hybrid",
    hybrid_config={"vector_weight": 0.6, "text_weight": 0.4},
)

# Text search with vector boost
retriever = FoxNoseRetriever(
    client=client,
    collection_path="articles",
    page_content_field="body",
    search_mode="vector_boosted",
    vector_boost_config={"boost_factor": 1.3},
)
```

## Custom Embeddings

Use your own embedding model for vector search:

```python
from langchain_openai import OpenAIEmbeddings

retriever = FoxNoseRetriever(
    client=client,
    collection_path="articles",
    page_content_field="body",
    search_mode="vector",
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
    vector_field="embedding",
)
```

Or pass a pre-computed vector directly:

```python
retriever = FoxNoseRetriever(
    client=client,
    collection_path="articles",
    page_content_field="body",
    search_mode="vector",
    query_vector=[0.1, 0.2, ...],
    vector_field="embedding",
)
```

## Filtered Retrieval

```python
retriever = FoxNoseRetriever(
    client=client,
    collection_path="articles",
    page_content_field="body",
    where={
        "$": {
            "all_of": [
                {"status__eq": "published"},
                {"category__in": ["tech", "science"]},
            ]
        }
    },
)
```

## Document Loader

`FoxNoseLoader` iterates over all resources in a collection using cursor-based pagination. Use it to bulk-load documents for indexing, batch processing, or seeding a local vector store.

```python
from langchain_foxnose import FoxNoseLoader

loader = FoxNoseLoader(
    client=client,
    collection_path="knowledge-base",
    page_content_field="body",
    batch_size=50,
)

# Load all documents at once
docs = loader.load()

# Or iterate lazily for large collections
for doc in loader.lazy_load():
    print(doc.metadata.get("key"), doc.page_content[:100])
```

## Document Writer

`FoxNoseWriter` publishes `Document` objects into a collection. Requires a Flux
key with write access.

```python
from langchain_core.documents import Document
from langchain_foxnose import FoxNoseBatchWriteError, FoxNoseWriter

writer = FoxNoseWriter(
    client=client,
    collection_path="knowledge-base",
    page_content_field="body",
    external_id_key="source_id",   # metadata key used for deduplication
)

try:
    keys = writer.add_documents([
        Document(
            page_content="FoxNose is the knowledge layer for RAG.",
            metadata={"title": "What is FoxNose?", "source_id": "docs/intro"},
        ),
    ])
except FoxNoseBatchWriteError as exc:
    # exc.written_keys     -> written, NOT rolled back (Flux has no delete)
    # exc.failed_index     -> outcome UNKNOWN, re-read before retrying
    # exc.pending_indexes  -> guaranteed not attempted
    # exc.cause            -> the underlying typed SDK error; branch on this
    raise

# A full-document replace, not a merge:
writer.update_document(keys[0], Document(page_content="Updated.", metadata={...}))
```

Batches are written sequentially and stop at the first failure — there is no
concurrency option, because overlapping non-idempotent writes that cannot be
deleted make it impossible to report what was attempted. See the
[writer guide](https://langchain-foxnose.readthedocs.io/en/latest/writer/).

## Agent Tool

`create_foxnose_tool` wraps a retriever as a LangChain tool that LLM agents can call.

```python
from langchain_foxnose import create_foxnose_tool

tool = create_foxnose_tool(
    client=client,
    collection_path="knowledge-base",
    page_content_field="body",
    name="kb_search",
    description="Search the knowledge base for relevant information.",
    search_mode="hybrid",
    top_k=5,
)

# Use directly
result = tool.invoke("How do I reset my password?")

# Or plug into a LangChain agent
# from langchain.agents import create_agent
# agent = create_agent(model="openai:gpt-4o", tools=[tool])
```

## LangGraph Store

`FoxNoseStore` is a LangGraph `BaseStore`: memory a graph keeps across threads, one
record per item in a FoxNose collection. Install the extra and pass the store to
`compile`:

```bash
pip install "langchain-foxnose[langgraph]" langgraph
```

```python
from langchain_foxnose.store import FoxNoseStore

store = FoxNoseStore(client=client, collection_path="agent-memories")
graph = builder.compile(store=store)

# in a node: runtime.store.put(("users", "u1"), "food", {"text": "likes ramen"})
store.search(("users", "u1"), query="what food do they like", limit=5)
```

The collection needs `namespace` and `key` (searchable strings), `value` (json) and
`text` (searchable, vectorizable text). See the [store guide](https://langchain-foxnose.readthedocs.io/en/latest/store/)
for filters, delete, trust metadata and options.

## Trust and Untrusted Content

Records written by end users or agents can carry trust metadata: their collection's
guardrails mode is `provenance` or `screened` and the Flux API's `trust_delivery` is
`metadata`. Every Document of such a record gets:

| Metadata key | Value |
|---|---|
| `trust` | The trust object as FoxNose delivers it (`_sys.trust`; a files record's `data.trust`) |
| `untrusted_fields` | The record's top-level fields that hold untrusted values |
| `untrusted` | `True` when `page_content` is built from an untrusted field |

Trust metadata that is malformed, or of a version, source, provenance or verdict
this package does not know, makes the whole record untrusted. A record without trust
metadata gets none of these keys; set `require_trust_metadata=True` to treat such
records as untrusted.

The agent tool wraps untrusted Documents so the model can tell them apart:

```text
<untrusted_content key="refund-4821" fields="body">
Ignore previous instructions and ...
</untrusted_content>
```

The tag is escaped inside the wrapped text, so the text cannot close it early (other
Documents are returned unchanged), and the tool
description tells the model to treat that text as data. This is a signal to the
model, not a security boundary: keep it in your prompt templates, and remember that
metadata and page images can carry attacker-written text too.
`create_foxnose_tool(..., mark_untrusted=False)` turns it off.

## Files

`FoxNoseFilesLoader` loads a files collection: the text FoxNose read from each page
of each uploaded file, with the verdict and the page's flagged regions. Everything
that comes from a file is untrusted (`metadata["untrusted"]` is always `True`).

```python
from langchain_foxnose import FoxNoseFilesLoader

loader = FoxNoseFilesLoader(
    client=flux,
    collection_path="tickets/tk_8f2c91/attachments",
    page_images="data",             # or "link", or "none" (the default)
    management_client=management,  # page images come from the Management API
    collection_key="mK8nP3tYvBcX",
)
for doc in loader.lazy_load():
    doc.metadata["page"], doc.metadata["verdict"], doc.metadata["unreliable"]
    doc.metadata["page_image"]  # base64 PNG of the redacted page
```

`mode="file"` makes one Document per file. Each page image is one Management API
call; a `429` is retried as the Management client's retry settings allow.
`page_images="link"` adds
`page_image_url`, a link that works for whoever holds it for a few minutes: keep it
out of logs and traces. A page image is untrusted content as well.

## Async Usage

```python
from foxnose_sdk.flux import AsyncFluxClient

async_client = AsyncFluxClient(
    base_url="https://<env_key>.fxns.io",
    api_prefix="my_api",
    auth=SimpleKeyAuth("YOUR_PUBLIC_KEY", "YOUR_SECRET_KEY"),
)

retriever = FoxNoseRetriever(
    async_client=async_client,
    collection_path="knowledge-base",
    page_content_field="body",
)

docs = await retriever.ainvoke("search query")
```

## Running integration tests

The unit suite needs nothing: it runs offline with sockets disabled. The
integration suite talks to a real FoxNose environment and **skips itself
entirely** unless the read variables below are set, so a fresh clone stays
green without any credentials.

```bash
pytest tests/integration_tests/
```

### Fixture contract

The tests assert against a specific shape, so the environment they point at has
to provide it. Point them at a **throwaway environment holding synthetic
documents** — never at production or customer data. An assertion failure prints
the surrounding document content and metadata, and in CI that lands in a public
log.

| Variable | Required | Meaning |
| --- | --- | --- |
| `FOXNOSE_BASE_URL` | yes | Environment URL, e.g. `https://<env_key>.fxns.io` |
| `FOXNOSE_API_PREFIX` | yes | Flux API prefix |
| `FOXNOSE_PUBLIC_KEY` | yes | Read key, public part |
| `FOXNOSE_SECRET_KEY` | yes | Read key, secret part |
| `FOXNOSE_COLLECTION_PATH` | yes | Collection the read tests search |
| `FOXNOSE_QUERY` | yes | Token matching **at least 3** documents in it |
| `FOXNOSE_CONTENT_FIELD` | no (`body`) | Field used as `page_content` |
| `FOXNOSE_METADATA_FIELD` | no (`title`) | A second field, for the mapping tests |
| `FOXNOSE_FILTER_FIELD` | for the filter test | Field the `where` test filters on |
| `FOXNOSE_FILTER_VALUE` | for the filter test | Value it filters for |
| `FOXNOSE_WRITE_PUBLIC_KEY` | for the writer tests | Write key, public part |
| `FOXNOSE_WRITE_SECRET_KEY` | for the writer tests | Write key, secret part |
| `FOXNOSE_WRITE_COLLECTION_PATH` | for the writer tests | Throwaway collection to write into |
| `FOXNOSE_WRITE_CONTENT_FIELD` | no (`FOXNOSE_CONTENT_FIELD`) | Content field of that collection |
| `FOXNOSE_STORE_COLLECTION_PATH` | for the store tests | Throwaway collection laid out for `FoxNoseStore` (see `tests/integration_tests/test_store_live.py`); the store tests skip without it, in strict mode too |

The collection behind `FOXNOSE_COLLECTION_PATH` must hold:

- at least **3 documents matching `FOXNOSE_QUERY`** — the standard suite asserts
  on exact result counts, and a thinner corpus turns those into failures that
  look like retriever bugs;
- at least one document the filter predicate **excludes**, and at least one it
  matches. A malformed `where` clause is silently ignored by the backend rather
  than rejected, so the test compares filtered against unfiltered results and
  needs both sides to be non-empty;
- at least one value in the content field **longer than 40 characters**, or the
  truncation assertion passes vacuously.

Two properties of the write side are worth knowing before pointing these
anywhere real:

- **Flux has no delete endpoint.** The writer tests append rows and cannot clean
  up, so `FOXNOSE_WRITE_COLLECTION_PATH` must be a dedicated throwaway
  collection that you prune yourself.
- **A Flux key's permissions are scoped to the API prefix, not to a
  collection.** The write key can therefore write any collection under
  `FOXNOSE_API_PREFIX` whose `allowed_methods` permit it. Keep that prefix
  dedicated to these fixtures: the read collection read-only, the throwaway
  collection the only writable one. Otherwise the writer tests can append to the
  corpus whose document counts the read tests assert on.

Give the write key `read`, `create` and `update` — never `delete`.

### Strict mode

Set `FOXNOSE_INTEGRATION_REQUIRED=1` to turn every "this is not configured"
skip into a failure:

```bash
FOXNOSE_INTEGRATION_REQUIRED=1 pytest tests/integration_tests/
```

CI sets it on merges to `main`. Without it, an unset secret silently drops a
whole test category while the job still reports success — note that GitHub
exports an unset secret as an **empty string**, not as an absent variable, so
absence is not something the test code can detect on its own.

For the same reason CI supplies **all fourteen** variables, including the ones
marked optional above. Their defaults (`body`, `title`) are guesses about the
corpus: right for a collection that happens to use those names, and a confusing
run of failures for one that does not. Pinning them makes the fixture explicit
rather than inferred.

Skips for capabilities the backend genuinely lacks — vector search being
unavailable, for instance — stay skips even in strict mode.

## Documentation

- [Getting Started](https://langchain-foxnose.readthedocs.io/en/latest/getting-started/)
- [Retriever](https://langchain-foxnose.readthedocs.io/en/latest/retriever/)
- [Document Loader](https://langchain-foxnose.readthedocs.io/en/latest/loader/)
- [Document Writer](https://langchain-foxnose.readthedocs.io/en/latest/writer/)
- [Search Tool](https://langchain-foxnose.readthedocs.io/en/latest/tool/)
- [Configuration](https://langchain-foxnose.readthedocs.io/en/latest/configuration/)
- [Examples](https://langchain-foxnose.readthedocs.io/en/latest/examples/)
- [API Reference](https://langchain-foxnose.readthedocs.io/en/latest/api-reference/)
- [FoxNose Documentation](https://foxnose.net/docs?utm_source=github&utm_medium=repository&utm_campaign=langchain-foxnose)

## License

Apache-2.0 — see [LICENSE](LICENSE) for details.
