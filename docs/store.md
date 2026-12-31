# LangGraph Store

`FoxNoseStore` is a LangGraph [`BaseStore`](https://langchain-ai.github.io/langgraph/reference/store/):
long-term memory that a graph keeps across threads, held in a FoxNose collection.
Each item is one record. Pass the store to `compile(store=...)` and every node reads
and writes it through `runtime.store`.

```bash
pip install "langchain-foxnose[langgraph]"
```

The extra installs `langgraph-checkpoint` (2.1 or later), which holds the store
interface; install `langgraph` as well to build graphs. Writes with `provenance` need
`foxnose-sdk` 0.11 or later.

## The collection

Create one collection for the store, with these fields. None of them is localizable.

| Field | Type | Settings |
| --- | --- | --- |
| `namespace` | string | searchable |
| `key` | string | searchable |
| `value` | json | not required |
| `text` | text | searchable, vectorizable, not required |

`value` holds the item's value exactly as you put it. `text` holds the text that
queries search (see [Text for search](#text-for-search)). The names are the defaults;
`namespace_field`, `key_field`, `value_field` and `text_field` change them.

Expose the collection on a Flux API with `get_one`, `get_many`, `create` and `update`,
and use a key with `read`, `create` and `update`. The store checks the collection's
schema before its first operation and raises `FoxNoseStoreError` listing every
problem it finds; `check_schema=False` turns the check off.

## Quick start

```python
from typing import TypedDict

from foxnose_sdk.auth import SimpleKeyAuth
from foxnose_sdk.flux import FluxClient
from langgraph.graph import START, StateGraph
from langgraph.runtime import Runtime

from langchain_foxnose.store import FoxNoseStore

client = FluxClient(
    base_url="https://<env_key>.fxns.io",
    api_prefix="agent_api",
    auth=SimpleKeyAuth("YOUR_PUBLIC_KEY", "YOUR_SECRET_KEY"),
)
store = FoxNoseStore(client=client, collection_path="agent-memories")


class State(TypedDict):
    user_id: str
    message: str
    memories: list[str]


def recall(state: State, runtime: Runtime) -> dict:
    namespace = ("users", state["user_id"], "memories")
    runtime.store.put(namespace, "last_message", {"text": state["message"]})
    found = runtime.store.search(namespace, query=state["message"], limit=5)
    return {"memories": [item.value["text"] for item in found]}


builder = StateGraph(State)
builder.add_node(recall)
builder.add_edge(START, "recall")
graph = builder.compile(store=store)

graph.invoke({"user_id": "u1", "message": "I like ramen", "memories": []})
```

`store.put`, `get`, `search`, `delete` and `list_namespaces` work outside a graph
too. For async graphs pass `async_client=AsyncFluxClient(...)`; with only a sync
client, the async methods run it in a worker thread.

## Namespaces and keys

A namespace is a tuple of labels such as `("users", "u1", "memories")`. Labels are
non-empty strings without `.` or `:`, and the first label of a put cannot be
`langgraph`, as in LangGraph's own stores. Every item of the same namespace and key is one record;
a second put replaces its value.

The Python and JS packages write the same records, so both can share one collection.

## Text for search

On each put the store fills `text` from the value. By default it holds the whole
value as JSON. `index_fields` picks paths instead, in LangGraph's path syntax:

```python
store = FoxNoseStore(
    client=client,
    collection_path="agent-memories",
    index_fields=["text", "tags[*]"],
)
store.put(("users", "u1"), "trip", {"text": "Trip to Kyoto", "tags": ["travel"]})
store.put(("users", "u1"), "draft", {"text": "not for search"}, index=False)
```

`index=[...]` on a put overrides `index_fields` for that item; `index=False` leaves its
`text` empty, so queries do not find it. FoxNose embeds `text` itself, so the store
takes no embedding model.

## Search

Without a query, `search` returns the items under a namespace prefix in creation
order, with `filter`, `limit` and `offset`:

```python
store.search(("users", "u1"), filter={"kind": "preference"}, limit=20)
```

With a query, results are ranked and carry `score`:

```python
store.search(("users", "u1"), query="what food do they like", limit=5)
```

`search_mode` sets how a query ranks: `"hybrid"` (default), `"vector"` or `"text"`.
A query shorter than 3 characters runs as text search. `offset + limit` cannot exceed
100 for a query. `search_fields` and `similarity_threshold` tune what a query searches
and how close a vector match must be.

### Filters

Filters match top-level keys of the value. A plain value or `$eq` matches an equal
value, and `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in` and `$nin` work as in LangGraph's
`InMemoryStore`, with three differences:

- Equality is type-sensitive: `True` does not equal `1`, while `1` equals `1.0`.
- `$gt`, `$gte`, `$lt` and `$lte` on a value that is not a number do not match; they
  raise nothing.
- `$in` and `$nin` take a list.

Without a query, filters run in the client over at most `max_scan` records per call
(default 2,000), and the store raises `FoxNoseStoreError` when a search reads that many
without finding enough matches. To filter in FoxNose instead, list the keys in
`filter_fields` and give the collection a field of the same name for each:

```python
store = FoxNoseStore(
    client=client,
    collection_path="agent-memories",
    filter_fields=["kind"],  # the collection has a searchable string field "kind"
)
```

The store copies each listed key from the value into its field on every put. A field
must be string, text, number, integer or boolean, searchable and not required, and a
put whose value holds another type under that key raises `ValueError`.

A search with a query accepts only filters FoxNose can apply: keys in `filter_fields`,
compared with a plain value, `$eq`, or a number with `$gt`, `$gte`, `$lt` or `$lte`.
Any other filter raises `ValueError` before a request is sent.

## Delete

`store.delete(namespace, key)` hides the item: `get`, `search` and `list_namespaces`
stop returning it. The record stays in the collection with only its namespace and key;
a later put of the same namespace and key restores it with the new value.

## Trust metadata

When a record carries trust metadata (its collection's guardrails mode is `provenance`
or `screened` and the Flux API's `trust_delivery` is `metadata`), the items the store
returns are `FoxNoseItem` and `FoxNoseSearchItem` with `trust`, `untrusted` and
`untrusted_fields`, the same keys the retriever adds to Document metadata. They are
`None` on records without trust metadata, and `item.dict()` includes them only when
present.

`provenance={...}` is sent with every write, to declare which fields hold untrusted
content for the collection's guardrails.

## Concurrency and TTL

Writes are last-write-wins: two stores putting the same namespace and key keep the
later value. The store does not support TTL (`supports_ttl` is `False`).

## Reference

| Option | Default | Meaning |
| --- | --- | --- |
| `client` / `async_client` | — | Flux clients; at least one |
| `collection_path` | — | The store's collection, e.g. `agent-memories` or `users/<owner_key>/memories` |
| `namespace_field`, `key_field`, `value_field` | `namespace`, `key`, `value` | Field names |
| `text_field` | `text` | Field for search text; `None` for none |
| `index_fields` | `["$"]` | Paths whose text goes into `text_field` |
| `filter_fields` | `()` | Value keys copied into fields of the same name |
| `search_mode` | `hybrid` | `hybrid`, `vector` or `text` |
| `search_fields` | `[text_field]` | Fields a query searches; `text_field` or entries of `filter_fields` |
| `similarity_threshold` | `None` | Minimum vector similarity |
| `provenance` | `None` | Provenance sent with every write |
| `max_scan` | `2000` | Most records one search or `list_namespaces` call reads |
| `check_schema` | `True` | Check the collection before the first operation |
