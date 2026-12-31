# langchain-foxnose

[FoxNose](https://foxnose.net?utm_source=readthedocs&utm_medium=documentation&utm_campaign=langchain-foxnose) is a hosted database your AI agent reads from and writes to over REST and MCP. It checks what your users and other agents put into it for threats before your agent reads it.

This package is the LangChain integration.

## Why langchain-foxnose?

FoxNose eliminates the "DIY RAG problem" where developers need to stitch together a primary database + full-text search engine + vector database + ETL scripts. With FoxNose, you get:

- **No separate vector DB** — embeddings are automatic when fields are marked `vectorizable`
- **Single `_search` endpoint** — handles text + vector + hybrid + filters in one request
- **No ETL/sync** — content changes auto-update embeddings
- **Enterprise features** — environments, localization, versioning, RBAC out of the box

This package provides LangChain integrations that wrap the FoxNose Flux API:

- **`FoxNoseRetriever`** — query-based retrieval for RAG pipelines
- **`FoxNoseLoader`** — bulk document loading with cursor-based pagination
- **`create_foxnose_tool`** — search tool for LLM agents
- **`FoxNoseStore`** — LangGraph long-term memory in a FoxNose collection

## Quick Start

```bash
pip install langchain-foxnose
```

```python
from foxnose_sdk.flux import FluxClient
from foxnose_sdk.auth import SimpleKeyAuth
from langchain_foxnose import FoxNoseRetriever

client = FluxClient(
    base_url="https://<env_key>.fxns.io",
    api_prefix="my_api",
    auth=SimpleKeyAuth("YOUR_PUBLIC_KEY", "YOUR_SECRET_KEY"),
)

retriever = FoxNoseRetriever(
    client=client,
    collection_path="knowledge-base",
    page_content_field="body",
    search_mode="hybrid",
    top_k=5,
)

docs = retriever.invoke("How do I reset my password?")
```

## Next Steps

- [Getting Started](getting-started.md) — installation, prerequisites, first retriever
- [Retriever](retriever.md) — deep dive into `FoxNoseRetriever`
- [Document Loader](loader.md) — bulk-load documents with `FoxNoseLoader`
- [Search Tool](tool.md) — agent-ready search with `create_foxnose_tool`
- [LangGraph Store](store.md) — long-term memory for LangGraph with `FoxNoseStore`
- [Configuration](configuration.md) — all parameters explained
- [Examples](examples.md) — common patterns and use cases
- [API Reference](api-reference.md) — auto-generated from source
- [FoxNose Documentation](https://foxnose.net/docs?utm_source=readthedocs&utm_medium=documentation&utm_campaign=langchain-foxnose) — main FoxNose platform docs
