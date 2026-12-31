"""Live tests for FoxNoseStore against a configured FoxNose environment.

They need the write variables and ``FOXNOSE_STORE_COLLECTION_PATH``: a collection
under ``FOXNOSE_API_PREFIX`` laid out as in docs/store.md (``namespace`` and ``key``
searchable strings, ``value`` json, ``text`` searchable text, plus a searchable string
field ``kind`` for the ``filter_fields`` test), exposed with get_one, get_many, create
and update. Without that variable the tests skip, in strict mode too, until the
collection is provisioned.

Queries run in text mode, so the tests do not depend on vector search. Every run
writes under a fresh namespace; deleted items stay in the collection as retired
records, so it needs pruning out of band like the writer's collection.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("langgraph.store.base")

from langchain_foxnose.store import FoxNoseItem, FoxNoseStore


@pytest.fixture(scope="session")
def store_collection_path(write_collection_path: str) -> str:
    path = os.environ.get("FOXNOSE_STORE_COLLECTION_PATH")
    if not path:
        pytest.skip("Store tests need FOXNOSE_STORE_COLLECTION_PATH")
    return path


@pytest.fixture()
def namespace() -> tuple[str, ...]:
    return ("it", uuid.uuid4().hex)


@pytest.fixture()
def live_store(write_flux_client: Any, store_collection_path: str) -> Iterator[FoxNoseStore]:
    yield FoxNoseStore(
        client=write_flux_client,
        collection_path=store_collection_path,
        search_mode="text",
        filter_fields=["kind"],
    )


def test_round_trip_update_and_delete(live_store: FoxNoseStore, namespace: tuple[str, ...]) -> None:
    value = {"text": "likes ramen", "kind": "food", "note": None, "tags": [1, [2, {"a": None}]]}
    live_store.put(namespace, "pref", value)
    item = live_store.get(namespace, "pref")
    assert isinstance(item, FoxNoseItem)
    assert item.value == value
    assert item.namespace == namespace
    assert item.created_at <= item.updated_at

    live_store.put(namespace, "pref", {"text": "likes udon", "kind": "food"})
    assert live_store.get(namespace, "pref").value == {"text": "likes udon", "kind": "food"}  # type: ignore[union-attr]

    live_store.delete(namespace, "pref")
    assert live_store.get(namespace, "pref") is None
    assert live_store.search(namespace) == []
    assert live_store.list_namespaces(prefix=namespace) == []

    live_store.put(namespace, "pref", {"text": "likes soba", "kind": "food"})
    assert live_store.get(namespace, "pref").value["text"] == "likes soba"  # type: ignore[union-attr]


def test_one_record_per_namespace_and_key(
    live_store: FoxNoseStore,
    write_flux_client: Any,
    store_collection_path: str,
    namespace: tuple[str, ...],
) -> None:
    other = FoxNoseStore(
        client=write_flux_client, collection_path=store_collection_path, filter_fields=["kind"]
    )
    live_store.put(namespace, "k", {"by": "one"})
    other.put(namespace, "k", {"by": "two"})
    assert live_store.get(namespace, "k").value == {"by": "two"}  # type: ignore[union-attr]
    response = write_flux_client.search(
        store_collection_path,
        body={"where": {"$": {"all_of": [{"namespace__eq": ".".join(namespace) + "."}]}}},
    )
    assert len(response["results"]) == 1


def test_search_and_list_namespaces(live_store: FoxNoseStore, namespace: tuple[str, ...]) -> None:
    marker = uuid.uuid4().hex[:12]
    live_store.put((*namespace, "a"), "1", {"text": f"ramen {marker}", "kind": "food", "n": 1})
    live_store.put((*namespace, "a"), "2", {"text": f"tea {marker}", "kind": "drink", "n": 2})
    live_store.put((*namespace, "b"), "3", {"text": f"ramen shop {marker}", "kind": "place"})

    everything = live_store.search(namespace, limit=10)
    assert sorted(i.key for i in everything) == ["1", "2", "3"]
    assert [i.key for i in live_store.search(namespace, filter={"n": {"$gte": 2}})] == ["2"]

    ranked = live_store.search(namespace, query=marker, filter={"kind": "food"}, limit=5)
    assert [i.key for i in ranked] == ["1"]
    assert ranked[0].score is not None

    assert live_store.list_namespaces(prefix=namespace) == [
        (*namespace, "a"),
        (*namespace, "b"),
    ]
    assert live_store.list_namespaces(prefix=namespace, max_depth=len(namespace)) == [namespace]


async def test_async_round_trip(
    async_write_flux_client: Any, store_collection_path: str, namespace: tuple[str, ...]
) -> None:
    store = FoxNoseStore(
        async_client=async_write_flux_client,
        collection_path=store_collection_path,
        search_mode="text",
        filter_fields=["kind"],
    )
    await store.aput(namespace, "k", {"text": "async", "kind": "x"})
    item = await store.aget(namespace, "k")
    assert item is not None and item.value == {"text": "async", "kind": "x"}
    await store.adelete(namespace, "k")
    assert await store.aget(namespace, "k") is None
