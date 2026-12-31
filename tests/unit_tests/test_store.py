"""FoxNoseStore over a real SDK client and an in-process Flux (``fake_flux``)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
from foxnose_sdk.auth import SimpleKeyAuth
from foxnose_sdk.errors import FoxnoseAPIError
from foxnose_sdk.flux import AsyncFluxClient, FluxClient
from langgraph.store.base import (
    GetOp,
    InvalidNamespaceError,
    Item,
    ListNamespacesOp,
    MatchCondition,
    PutOp,
    SearchItem,
    SearchOp,
)

from langchain_foxnose._store_logic import (
    MalformedCursorError,
    compare_values,
    decode_namespace,
    encode_namespace,
    external_id,
    fits_type,
    next_token,
    pushdown_conditions,
    validate_filter,
)
from langchain_foxnose.store import (
    FoxNoseItem,
    FoxNoseSearchItem,
    FoxNoseStore,
    FoxNoseStoreError,
)
from tests.conftest import WIRE_BASE_URL, inject_wire_transport
from tests.unit_tests.fake_flux import FakeFlux

# Shared with the JS package's tests: both must produce these ids.
EXTERNAL_ID_VECTORS = [
    (
        ("users", "u1", "memories"),
        "food",
        "lg:d9ac93bf8285c65879de7d709951b4db565fcf50afb3309fffc7df094aa1998d",
    ),
    (("a",), "b\x00c", "lg:8779edd06f65e3a83071760f139fcca175126820eb8fadb6db5d36a123cd66c8"),
    (
        ("ünï", "日本"),
        "ключ",
        "lg:7240b78272c66a1ce891a2223f25684fd185491f69a13586738925a13135efb7",
    ),
    (("a", "b"), "", "lg:7f5495bebe27b693f87a5b2f135e7b63aca40f9c35f80c52951b2b6389ea53ec"),
]

TRUST = {
    "version": 1,
    "source": "record_write",
    "provenance": "recorded",
    "screened": False,
    "path_format": "json_pointer",
    "tainted_paths": ["/value", "/text"],
    "writers": {"/value": "flux_key", "/text": "flux_key"},
    "sources": {},
}


def _client(flux: FakeFlux) -> FluxClient:
    client = FluxClient(base_url=WIRE_BASE_URL, api_prefix="api", auth=SimpleKeyAuth("pk", "sk"))
    inject_wire_transport(client, flux.transport)
    return client


def _async_client(flux: FakeFlux) -> AsyncFluxClient:
    client = AsyncFluxClient(
        base_url=WIRE_BASE_URL, api_prefix="api", auth=SimpleKeyAuth("pk", "sk")
    )
    inject_wire_transport(client, flux.transport, is_async=True)
    return client


def make_store(flux: FakeFlux, **kwargs: Any) -> FoxNoseStore:
    # The schema check has its own tests; elsewhere it would add a GET to every log.
    kwargs.setdefault("check_schema", False)
    return FoxNoseStore(client=_client(flux), collection_path="memories", **kwargs)


@pytest.fixture
def flux() -> FakeFlux:
    return FakeFlux()


@pytest.fixture
def store(flux: FakeFlux) -> FoxNoseStore:
    return make_store(flux, filter_fields=["kind"])


def writes(flux: FakeFlux) -> list[tuple[str, str]]:
    return [(r["method"], r["path"]) for r in flux.requests if r["method"] != "POST"] + [
        (r["method"], r["path"])
        for r in flux.requests
        if r["method"] == "POST" and not r["path"].endswith("_search")
    ]


# --- pure helpers ---------------------------------------------------------------------


class TestCodec:
    @pytest.mark.parametrize(("namespace", "key", "expected"), EXTERNAL_ID_VECTORS)
    def test_external_id_vectors(self, namespace: tuple[str, ...], key: str, expected: str) -> None:
        assert external_id(namespace, key) == expected
        assert len(expected) == 67

    def test_external_id_separates_namespace_from_key(self) -> None:
        assert external_id(("a", "b"), "c") != external_id(("a",), "b.c")
        assert external_id(("a",), "b\x00c") != external_id(("a", "b"), "c")

    def test_namespace_round_trip(self) -> None:
        assert encode_namespace(("users", "u1")) == "users.u1."
        assert decode_namespace("users.u1.") == ("users", "u1")
        assert encode_namespace(()) == ""

    def test_decode_rejects_other_strings(self) -> None:
        with pytest.raises(ValueError):
            decode_namespace("users.u1")

    def test_next_token_takes_only_the_token(self) -> None:
        assert next_token({"next": "https://evil.example/x/_search?limit=5&next=abc"}) == "abc"
        assert next_token({"next": None}) is None
        assert next_token({}) is None
        for bad in ("https://h/_search?limit=5", "", 5, "https://h/_search?next="):
            with pytest.raises(MalformedCursorError):
                next_token({"next": bad})


class TestPushdown:
    def test_safe_conditions_are_sent(self) -> None:
        conds, unmirrored, unsupported = pushdown_conditions(
            {"kind": "food", "score": {"$gte": 3, "$lt": 9.5}}, {"kind": None, "score": None}
        )
        assert conds == [{"kind__eq": "food"}, {"score__gte": 3}, {"score__lt": 9.5}]
        assert unmirrored == unsupported == []

    @pytest.mark.parametrize(
        "cond",
        [
            None,
            {"$ne": "x"},
            ["a"],
            {"nested": 1},
            {"$eq": None},
            {"$gt": "a"},
            {"$gt": True},
            {"$in": ["a"]},
            {"$eq": "a", "$ne": "b"},
        ],
    )
    def test_unsupported_conditions_stay_in_the_client(self, cond: Any) -> None:
        for mirrors in ({"kind": None}, {}):
            assert pushdown_conditions({"kind": cond}, mirrors) == ([], [], ["kind"])

    def test_keys_that_are_not_mirrored_are_not_sent(self) -> None:
        assert pushdown_conditions({"kind": "food"}, {}) == ([], ["kind"], [])
        assert pushdown_conditions(None, {}) == ([], [], [])

    @pytest.mark.parametrize(
        ("declared", "cond", "sent"),
        [
            ("string", "a", True),
            ("string", 1, False),
            ("text", {"$eq": "a"}, True),
            ("number", 1.5, True),
            ("number", True, False),
            ("number", {"$gt": 1}, True),
            ("integer", 2, True),
            ("integer", 2.0, True),
            ("integer", 2.5, False),
            ("boolean", False, True),
            ("boolean", 0, False),
            ("string", {"$gt": 1}, False),
            ("boolean", {"$lt": 1}, False),
        ],
    )
    def test_operands_must_fit_the_declared_type(
        self, declared: str, cond: Any, sent: bool
    ) -> None:
        conds, _, unsupported = pushdown_conditions({"f": cond}, {"f": declared})
        assert bool(conds) is sent
        assert (unsupported == ["f"]) is not sent


class TestCompareValues:
    """The client filter is LangGraph's, with type-sensitive JSON equality."""

    @pytest.mark.parametrize(
        ("item", "flt", "expected"),
        [
            ("a", "a", True),
            (None, None, True),
            (None, {"$ne": "x"}, True),
            ([1, 2], [1, 2], True),
            ([1, 2], [1], False),
            ({"a": {"b": 1}}, {"a": {"b": 1}}, True),
            ({"a": 1}, {"a": {"b": 1}}, False),
            (5, {"$gt": 4, "$lte": 5}, True),
            # range operators never raise: a non-number does not match
            ("x", {"$gt": 4}, False),
            (None, {"$lt": 4}, False),
            (True, {"$gte": 1}, False),
            # equality is type-sensitive and the same in Python and JS
            (True, 1, False),
            (1, True, False),
            (False, 0, False),
            (1, 1.0, True),
            (1, {"$eq": 1.0}, True),
            (True, {"$ne": 1}, True),
            ("1", 1, False),
            (None, 0, False),
            ([True], [1], False),
            ({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}, True),
            ([1, 2], {"$eq": [1, 2]}, True),
            ([1, 2], {"$eq": [2, 1]}, False),
            ({"a": 1}, {"$eq": {"a": 1}}, True),
            ({"a": 1, "b": 2}, {"$eq": {"a": 1}}, False),
            ({"a": True}, {"$eq": {"a": 1}}, False),
            ("b", {"$in": ["a", "b"]}, True),
            (1, {"$in": [True]}, False),
            ("c", {"$nin": ["a", "b"]}, True),
            (None, {"$nin": [None]}, False),
        ],
    )
    def test_table(self, item: Any, flt: Any, expected: bool) -> None:
        assert compare_values(item, flt) is expected

    def test_integers_beyond_the_safe_range_are_refused(self) -> None:
        with pytest.raises(ValueError, match="store it as a string"):
            validate_filter({"a": 2**53})
        assert fits_type(2**53 - 1, "integer")
        assert not fits_type(2**53, "integer")
        assert not fits_type(2.0**60, "integer")
        assert fits_type(2.0**60, "number")

    def test_in_needs_a_list(self) -> None:
        with pytest.raises(ValueError, match=r"\$in needs a list"):
            validate_filter({"a": {"$in": "abc"}})


# --- construction ---------------------------------------------------------------------


class TestConstruction:
    def test_provenance_needs_a_client_that_sends_it(self, flux: FakeFlux) -> None:
        class OldClient:
            def create_resource(self, path: str, data: Any, *, key: str | None = None) -> Any:
                raise AssertionError

        with pytest.raises(ValueError, match=r"foxnose-sdk 0\.11"):
            FoxNoseStore(
                client=OldClient(),  # type: ignore[arg-type]
                collection_path="memories",
                provenance={"untrusted_fields": ["value"]},
            )

    def test_needs_a_client(self) -> None:
        with pytest.raises(ValueError, match="client"):
            FoxNoseStore(collection_path="memories")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"collection_path": ""},
            {"namespace_field": "_sys"},
            {"key_field": "namespace"},
            {"text_field": "value"},
            {"filter_fields": ["key"]},
            {"filter_fields": ["kind", "kind"]},
            {"search_mode": "fuzzy"},
            {"index_fields": "$"},
            {"search_fields": "text"},
            {"search_fields": ["content"]},
            {"text_field": None, "search_fields": ["text"]},
            {"provenance": ["value"]},
            {"max_scan": 0},
        ],
    )
    def test_rejects_bad_options(self, flux: FakeFlux, kwargs: dict[str, Any]) -> None:
        options = {"collection_path": "memories", **kwargs}
        with pytest.raises(ValueError):
            FoxNoseStore(client=_client(flux), **options)

    def test_does_not_support_ttl(self, store: FoxNoseStore) -> None:
        assert store.supports_ttl is False
        with pytest.raises(NotImplementedError):
            store.put(("a",), "k", {"x": 1}, ttl=5)
        with pytest.raises(NotImplementedError):
            store.batch([PutOp(("a",), "k", {"x": 1}, ttl=5)])

    def test_sync_batch_needs_the_sync_client(self, flux: FakeFlux) -> None:
        store = FoxNoseStore(async_client=_async_client(flux), collection_path="memories")
        with pytest.raises(ValueError, match="sync client"):
            store.get(("a",), "k")


# --- validation -----------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize(
        "namespace",
        [(), ("langgraph", "x"), ("a.b",), ("",), ("a\x00",), ("a", 1), ("a:b",), ("\ud800",)],
    )
    def test_put_namespace(self, store: FoxNoseStore, namespace: Any) -> None:
        with pytest.raises(InvalidNamespaceError):
            store.batch([PutOp(namespace, "k", {"x": 1})])

    def test_key_must_be_valid_unicode(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        for op in (GetOp(("a",), "\udc00"), PutOp(("a",), "\udc00", {"x": 1})):
            with pytest.raises(ValueError, match="lone surrogates"):
                store.batch([op])
        assert flux.requests == []

    def test_ops_passed_to_batch_are_checked_too(self, store: FoxNoseStore) -> None:
        # a "." would let ("a.b",) address ("a", "b")
        with pytest.raises(InvalidNamespaceError):
            store.batch([GetOp(("a.b",), "k")])
        with pytest.raises(InvalidNamespaceError):
            store.batch([SearchOp(("a.b",))])
        with pytest.raises(InvalidNamespaceError):
            store.batch([ListNamespacesOp((MatchCondition("prefix", ("a.b",)),))])

    @pytest.mark.parametrize(
        "value",
        [
            {"x": math.nan},
            {"x": math.inf},
            {"x": [2**53]},
            {"x": -(2**60)},
            {1: "a"},
            {"x": {2: "a"}},
            {"x": {1, 2}},
            {"x": datetime.now()},
            ["not", "a", "mapping"],
        ],
    )
    def test_values_must_be_json_objects(
        self, store: FoxNoseStore, flux: FakeFlux, value: Any
    ) -> None:
        with pytest.raises(ValueError):
            store.batch([PutOp(("a",), "k", value)])
        assert flux.requests == []

    def test_unknown_filter_operator(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        with pytest.raises(ValueError, match=r"\$regex"):
            store.search(("a",), filter={"x": {"$regex": "a"}})
        assert flux.requests == []

    def test_bad_index(self, store: FoxNoseStore) -> None:
        with pytest.raises(ValueError, match="index"):
            store.batch([PutOp(("a",), "k", {"x": 1}, index="x")])  # type: ignore[arg-type]

    def test_nothing_is_sent_when_any_op_is_invalid(
        self, store: FoxNoseStore, flux: FakeFlux
    ) -> None:
        with pytest.raises(ValueError):
            store.batch([PutOp(("a",), "ok", {"x": 1}), PutOp(("a",), "bad", {"x": math.nan})])
        assert flux.requests == []


# --- put / get ------------------------------------------------------------------------


class TestPutGet:
    def test_record_layout(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("users", "u1"), "food", {"content": "ramen", "kind": "taste", "n": None})
        create = [r for r in flux.requests if r["path"] == "/api/memories/"]
        assert create == [
            {
                "method": "POST",
                "path": "/api/memories/",
                "params": {},
                "body": {
                    "data": {
                        "namespace": "users.u1.",
                        "key": "food",
                        "value": {"content": "ramen", "kind": "taste", "n": None},
                        "text": '{"content": "ramen", "kind": "taste", "n": null}',
                        "kind": "taste",
                    },
                    "key": external_id(("users", "u1"), "food"),
                },
            }
        ]

    def test_value_round_trips_exactly(self, store: FoxNoseStore) -> None:
        value = {"a": None, "b": [1, {"c": [None, 2.5]}], "d": {"e": ""}, "t": True}
        store.put(("users", "u1"), "k", value)
        item = store.get(("users", "u1"), "k")
        assert isinstance(item, FoxNoseItem) and isinstance(item, Item)
        assert item.value == value
        assert item.namespace == ("users", "u1")
        assert item.key == "k"
        assert item.created_at == datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc)

    def test_tuples_are_stored_as_lists(self, store: FoxNoseStore) -> None:
        store.put(("a",), "k", {"t": (1, 2)})
        assert store.get(("a",), "k").value == {"t": [1, 2]}  # type: ignore[union-attr]

    def test_missing_item(self, store: FoxNoseStore) -> None:
        assert store.get(("a",), "nope") is None

    def test_update_replaces_the_record(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a",), "k", {"x": 1, "kind": "a"})
        store.put(("a",), "k", {"y": 2})
        assert len(flux.records) == 1
        (record,) = flux.records.values()
        assert record["data"] == {
            "namespace": "a.",
            "key": "k",
            "value": {"y": 2},
            "text": '{"y": 2}',
        }
        assert flux.requests[-1]["method"] == "PUT"

    def test_same_key_in_other_namespace_is_another_item(self, store: FoxNoseStore) -> None:
        store.put(("a",), "k", {"x": 1})
        store.put(("a", "b"), "k", {"x": 2})
        assert store.get(("a",), "k").value == {"x": 1}  # type: ignore[union-attr]
        assert store.get(("a", "b"), "k").value == {"x": 2}  # type: ignore[union-attr]

    def test_conflict_on_create_updates_the_existing_record(
        self, store: FoxNoseStore, flux: FakeFlux
    ) -> None:
        # Another writer created the item between our lookup and our create.
        flux.external_ids[external_id(("a",), "k")] = "pending"

        def race(request: httpx.Request) -> None:
            return None

        key = flux.insert(
            {"namespace": "zzz.", "key": "k", "value": {"x": 0}},
            external_id=external_id(("a",), "k"),
        )
        # The record is not visible to the first lookup (other namespace), then
        # "appears" for the second one.
        original = flux._search

        def search_then_reveal(body: dict[str, Any], token: str | None) -> httpx.Response:
            response = original(body, token)
            flux.data_of(key)["namespace"] = "a."
            return response

        flux._search = search_then_reveal  # type: ignore[method-assign]
        store.put(("a",), "k", {"x": 1})
        assert flux.data_of(key)["value"] == {"x": 1}
        methods = [r["method"] for r in flux.requests]
        assert methods == ["POST", "POST", "POST", "PUT"]  # lookup, create 409, lookup, put

    def test_conflict_with_an_unreadable_record(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        flux.external_ids[external_id(("a",), "k")] = "held"
        with pytest.raises(FoxNoseStoreError, match="cannot be read"):
            store.put(("a",), "k", {"x": 1})

    def test_duplicates_are_reported_not_guessed(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        flux.insert({"namespace": "a.", "key": "k", "value": {"x": 1}})
        flux.insert({"namespace": "a.", "key": "k", "value": {"x": 2}})
        with pytest.raises(FoxNoseStoreError, match="matches 2 records"):
            store.get(("a",), "k")
        with pytest.raises(FoxNoseStoreError, match="matches 2 records"):
            store.put(("a",), "k", {"x": 3})
        assert all(r["path"].endswith("_search") for r in flux.requests)

    def test_records_without_data(self, flux: FakeFlux) -> None:
        flux.insert({"namespace": "a.", "key": "k", "value": {}})
        flux.get_one = False
        store = make_store(flux, check_schema=False)
        with pytest.raises(FoxNoseStoreError, match="get_one"):
            store.get(("a",), "k")

    @pytest.mark.skipif(
        "provenance" not in inspect.signature(FluxClient.create_resource).parameters,
        reason="provenance needs foxnose-sdk 0.11 or later",
    )
    def test_provenance_is_sent_with_every_write(self, flux: FakeFlux) -> None:
        provenance = {"untrusted_fields": ["value", "text"], "source": "agent"}
        store = make_store(flux, provenance=provenance)
        store.put(("a",), "k", {"x": 1})
        store.put(("a",), "k", {"x": 2})
        store.delete(("a",), "k")
        bodies = [r["body"] for r in flux.requests if not r["path"].endswith("_search")]
        assert [b["provenance"] for b in bodies] == [provenance] * 3

    def test_held_write_is_logged(self, flux: FakeFlux, caplog: pytest.LogCaptureFixture) -> None:
        flux.held = True
        store = make_store(flux)
        with caplog.at_level(logging.INFO, logger="langchain_foxnose.store"):
            store.put(("a",), "k", {"x": 1})
        assert "held for screening" in caplog.text
        assert store.get(("a",), "k") is None

    def test_write_errors_propagate(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        flux.fail_next = [
            httpx.Response(200, json={"results": [], "next": None}),
            httpx.Response(422, json={"error_code": "validation_error", "message": "no"}),
        ]
        with pytest.raises(FoxnoseAPIError) as raised:
            store.put(("a",), "k", {"x": 1})
        assert raised.value.status_code == 422


class TestText:
    def test_index_fields(self, flux: FakeFlux) -> None:
        store = make_store(flux, index_fields=["content", "tags[*]"])
        store.put(("a",), "k", {"content": "ramen", "tags": ["food", "noodles"], "x": 1})
        assert flux.data_of("r0001")["text"] == "ramen\nfood\nnoodles"

    def test_index_override_and_off(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a",), "k1", {"content": "ramen", "x": 1}, index=["content"])
        store.put(("a",), "k2", {"content": "tea"}, index=False)
        assert flux.data_of("r0001")["text"] == "ramen"
        assert "text" not in flux.data_of("r0002")

    def test_no_text_field(self, flux: FakeFlux) -> None:
        store = make_store(flux, text_field=None)
        store.put(("a",), "k", {"content": "ramen"}, index=["content"])
        assert "text" not in flux.data_of("r0001")
        with pytest.raises(ValueError, match="text_field or search_fields"):
            store.search(("a",), query="ramen")


# --- delete ---------------------------------------------------------------------------


class TestDelete:
    def test_retire_keeps_only_identity(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a", "b"), "k", {"content": "x", "kind": "y"})
        store.delete(("a", "b"), "k")
        assert flux.data_of("r0001") == {"namespace": ".a.b.", "key": "k"}
        assert store.get(("a", "b"), "k") is None
        assert store.search(("a",)) == []
        assert store.search(()) == []
        assert store.list_namespaces() == []

    def test_delete_of_missing_item_sends_no_write(
        self, store: FoxNoseStore, flux: FakeFlux
    ) -> None:
        store.delete(("a",), "nope")
        assert [r["method"] for r in flux.requests] == ["POST"]
        assert flux.requests[0]["path"].endswith("_search")

    def test_delete_twice_writes_once(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a",), "k", {"x": 1})
        store.delete(("a",), "k")
        store.delete(("a",), "k")
        assert sum(r["method"] == "PUT" for r in flux.requests) == 1

    def test_put_revives(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a",), "k", {"x": 1})
        store.delete(("a",), "k")
        store.put(("a",), "k", {"x": 2})
        assert len(flux.records) == 1
        assert store.get(("a",), "k").value == {"x": 2}  # type: ignore[union-attr]


# --- search ---------------------------------------------------------------------------


class TestSearch:
    def test_scope_and_filters(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("users", "u1"), "a", {"kind": "food", "n": 1})
        store.put(("users", "u1"), "b", {"kind": "place", "n": 2})
        store.put(("users", "u10"), "c", {"kind": "food", "n": 3})
        found = store.search(("users", "u1"), filter={"kind": "food"})
        assert [i.key for i in found] == ["a"]
        assert all(isinstance(i, FoxNoseSearchItem) and isinstance(i, SearchItem) for i in found)
        body = flux.requests[-1]["body"]
        assert body == {
            "where": {
                "$": {"all_of": [{"namespace__startswith": "users.u1."}, {"kind__eq": "food"}]}
            },
            "limit": 10,
        }

    def test_empty_prefix_excludes_retired(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.search(())
        assert flux.requests[-1]["body"]["where"] == {
            "$": {"all_of": [{"namespace__not_startswith": "."}]}
        }

    def test_client_filter_reads_whole_pages(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        for i in range(5):
            store.put(("a",), f"k{i}", {"n": i, "tags": ["x"] if i % 2 else []})
        found = store.search(("a",), filter={"tags": ["x"]}, limit=1, offset=1)
        assert [i.key for i in found] == ["k3"]
        assert flux.requests[-1]["body"]["limit"] == 100

    def test_ne_matches_absent_keys(self, store: FoxNoseStore) -> None:
        store.put(("a",), "k1", {"kind": "food"})
        store.put(("a",), "k2", {"other": 1})
        found = store.search(("a",), filter={"kind": {"$ne": "food"}})
        assert [i.key for i in found] == ["k2"]

    def test_pagination_follows_the_cursor_token(self, flux: FakeFlux) -> None:
        store = make_store(flux)
        for i in range(130):
            flux.insert({"namespace": "a.", "key": f"k{i:03d}", "value": {"i": i}})
        found = store.search(("a",), filter={"i": {"$gte": 0}}, limit=40, offset=90)
        assert [i.key for i in found] == [f"k{i:03d}" for i in range(90, 130)]
        searches = [r for r in flux.requests if r["path"].endswith("_search")]
        assert [s["params"] for s in searches] == [{}, {"next": "100"}]

    def test_max_scan(self, flux: FakeFlux) -> None:
        store = make_store(flux, max_scan=100)
        for i in range(250):
            flux.insert({"namespace": "a.", "key": f"k{i}", "value": {"i": i}})
        with pytest.raises(FoxNoseStoreError, match="max_scan"):
            store.search(("a",), filter={"i": -1})

    @pytest.mark.parametrize("filter", [None, {"i": {"$gte": 0}}])
    def test_max_scan_bounds_every_read(self, flux: FakeFlux, filter: Any) -> None:
        store = make_store(flux, max_scan=50)
        for i in range(120):
            flux.insert({"namespace": "a.", "key": f"k{i:03d}", "value": {"i": i}})
        with pytest.raises(FoxNoseStoreError, match="max_scan"):
            store.search(("a",), filter=filter, limit=80)
        limits = [r["body"]["limit"] for r in flux.requests]
        assert all(limit <= 50 for limit in limits)
        assert sum(limits) == 50
        flux.requests.clear()
        found = store.search(("a",), filter=filter, limit=30, offset=10)
        assert [i.key for i in found] == [f"k{i:03d}" for i in range(10, 40)]
        assert sum(r["body"]["limit"] for r in flux.requests) <= 50

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            (
                "hybrid",
                {
                    "search_mode": "hybrid",
                    "find_text": {"query": "ramen", "fields": ["text"]},
                    "vector_search": {"query": "ramen", "fields": ["text"], "top_k": 5},
                },
            ),
            (
                "vector",
                {
                    "search_mode": "vector",
                    "vector_search": {"query": "ramen", "fields": ["text"], "top_k": 5},
                },
            ),
            (
                "text",
                {"search_mode": "text", "find_text": {"query": "ramen", "fields": ["text"]}},
            ),
        ],
    )
    def test_query_bodies(self, flux: FakeFlux, mode: str, expected: dict[str, Any]) -> None:
        store = make_store(flux, search_mode=mode)
        store.search(("a",), query="ramen", limit=3, offset=2)
        body = flux.requests[-1]["body"]
        assert body == {
            **expected,
            "where": {"$": {"all_of": [{"namespace__startswith": "a."}]}},
            "limit": 5,
        }

    def test_similarity_threshold_and_search_fields(self, flux: FakeFlux) -> None:
        store = make_store(
            flux, similarity_threshold=0.2, filter_fields=["content"], search_fields=["content"]
        )
        store.search(("a",), query="ramen")
        body = flux.requests[-1]["body"]
        assert body["vector_search"] == {
            "query": "ramen",
            "fields": ["content"],
            "top_k": 10,
            "similarity_threshold": 0.2,
        }
        assert body["find_text"] == {"query": "ramen", "fields": ["content"]}

    def test_short_query_uses_text_mode(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.search(("a",), query="hi")
        body = flux.requests[-1]["body"]
        assert body["search_mode"] == "text"
        assert "vector_search" not in body

    def test_query_window_is_bounded(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        with pytest.raises(ValueError, match="cannot exceed 100"):
            store.search(("a",), query="ramen", limit=60, offset=41)
        assert flux.requests == []

    def test_query_results(self, store: FoxNoseStore) -> None:
        store.put(("a",), "k1", {"content": "ramen noodles", "kind": "food"})
        store.put(("a",), "k2", {"content": "green tea", "kind": "drink"})
        store.put(("b",), "k3", {"content": "ramen shop", "kind": "food"})
        found = store.search(("a",), query="ramen noodles", filter={"kind": "food"})
        assert [(i.key, i.score) for i in found] == [("k1", 1.0)]

    @pytest.mark.parametrize(
        "flt",
        [
            {"tags": ["x"]},
            {"kind": {"$ne": "x"}},
            {"kind": None},
            {"kind": {"$in": ["x"]}},
            {"other": {"nested": 1}},
            {"other": 1, "kind": {"$gt": "a"}},
        ],
    )
    def test_query_refuses_filters_flux_cannot_apply(
        self, store: FoxNoseStore, flux: FakeFlux, flt: dict[str, Any]
    ) -> None:
        # A ranked window cannot be paged, so a client-side filter could miss matches.
        with pytest.raises(ValueError, match="cannot run with a query") as caught:
            store.search(("a",), query="ramen", filter=flt)
        assert "filter_fields" not in str(caught.value)
        assert flux.requests == []

    def test_query_asks_for_mirrors_of_mirrorable_keys(
        self, store: FoxNoseStore, flux: FakeFlux
    ) -> None:
        with pytest.raises(ValueError, match=r"\['other'\] only if .* filter_fields"):
            store.search(("a",), query="ramen", filter={"other": 1, "kind": "food"})
        assert flux.requests == []

    def test_query_with_pushed_down_filter(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.search(("a",), query="ramen", filter={"kind": {"$eq": "food"}}, limit=2)
        body = flux.requests[-1]["body"]
        assert body["limit"] == 2 and body["vector_search"]["top_k"] == 2
        assert body["where"]["$"]["all_of"][1] == {"kind__eq": "food"}

    def test_zero_limit(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        assert store.search(("a",), limit=0) == []
        assert flux.requests == []


# --- list_namespaces ------------------------------------------------------------------


class TestCursors:
    """A cursor that cannot be followed fails the call instead of truncating it."""

    @pytest.mark.parametrize(
        "pages",
        [
            [{"results": [{"k": 1}], "next": "https://h/_search?limit=5"}],
            [{"results": [], "next": "https://h/_search?next=abc"}],
            [
                {"results": [{"k": 1}], "next": "https://h/_search?next=abc"},
                {"results": [{"k": 2}], "next": "https://h/_search?next=abc"},
            ],
        ],
    )
    @pytest.mark.parametrize("call", ["search", "list_namespaces"])
    def test_refused(
        self, store: FoxNoseStore, flux: FakeFlux, pages: list[dict[str, Any]], call: str
    ) -> None:
        def record(i: int) -> dict[str, Any]:
            return {
                "_sys": {
                    "key": f"r{i}",
                    "created_at": "2026-01-01T00:00:00Z",
                    "updated_at": "2026-01-01T00:00:00Z",
                },
                "data": {"namespace": "a.", "key": f"k{i}", "value": {"i": i}},
            }

        flux.fail_next = [
            httpx.Response(
                200,
                json={"results": [record(r["k"]) for r in p["results"]], "next": p["next"]},
            )
            for p in pages
        ]
        with pytest.raises(FoxNoseStoreError, match="cursor"):
            if call == "search":
                store.search(("a",), filter={"i": -1})
            else:
                store.list_namespaces()

    @pytest.mark.parametrize("stamp", ["yesterday", None, 5])
    def test_bad_timestamps_are_store_errors(
        self, store: FoxNoseStore, flux: FakeFlux, stamp: Any
    ) -> None:
        record = {
            "_sys": {"key": "r1", "created_at": stamp, "updated_at": stamp},
            "data": {"namespace": "a.", "key": "k", "value": {}},
        }
        flux.fail_next = [httpx.Response(200, json={"results": [record], "next": None})]
        with pytest.raises(FoxNoseStoreError, match="timestamp"):
            store.search(("a",))

    def test_list_namespaces_with_limit_zero_sends_nothing(
        self, store: FoxNoseStore, flux: FakeFlux
    ) -> None:
        assert store.list_namespaces(limit=0) == []
        assert flux.requests == []


class TestListNamespaces:
    @pytest.fixture
    def filled(self, store: FoxNoseStore) -> FoxNoseStore:
        for ns in [
            ("a", "b", "c"),
            ("a", "b", "d", "e"),
            ("a", "b", "d", "i"),
            ("a", "b", "f"),
            ("a", "c", "f"),
            ("x",),
        ]:
            store.put(ns, "k", {"v": 1})
        return store

    def test_docstring_example(self, filled: FoxNoseStore) -> None:
        assert filled.list_namespaces(prefix=("a", "b"), max_depth=3) == [
            ("a", "b", "c"),
            ("a", "b", "d"),
            ("a", "b", "f"),
        ]

    def test_prefix_is_sent_to_flux(self, filled: FoxNoseStore, flux: FakeFlux) -> None:
        filled.list_namespaces(prefix=("a", "*", "f"))
        assert flux.requests[-1]["body"]["where"] == {
            "$": {"all_of": [{"namespace__startswith": "a."}]}
        }

    def test_wildcards_suffix_offset(self, filled: FoxNoseStore) -> None:
        assert filled.list_namespaces(prefix=("a", "*", "f")) == [("a", "b", "f"), ("a", "c", "f")]
        assert filled.list_namespaces(suffix=("f",)) == [("a", "b", "f"), ("a", "c", "f")]
        assert filled.list_namespaces(limit=2, offset=1) == [
            ("a", "b", "d", "e"),
            ("a", "b", "d", "i"),
        ]

    def test_max_scan(self, flux: FakeFlux) -> None:
        store = make_store(flux, max_scan=30)
        for i in range(150):
            flux.insert({"namespace": f"n{i}.", "key": "k", "value": {}})
        with pytest.raises(FoxNoseStoreError, match="max_scan"):
            store.list_namespaces()
        assert [r["body"]["limit"] for r in flux.requests] == [30]


# --- batch ----------------------------------------------------------------------------


class TestBatch:
    def test_reads_see_the_state_before_writes(self, store: FoxNoseStore) -> None:
        store.put(("a",), "k", {"x": 1})
        results = store.batch(
            [
                PutOp(("a",), "k", {"x": 2}),
                GetOp(("a",), "k"),
                SearchOp(("a",)),
                ListNamespacesOp(),
                PutOp(("b",), "k", {"x": 3}),
            ]
        )
        assert results[0] is None and results[4] is None
        assert results[1].value == {"x": 1}  # type: ignore[union-attr]
        assert [i.value for i in results[2]] == [{"x": 1}]  # type: ignore[union-attr]
        assert results[3] == [("a",)]
        assert store.get(("a",), "k").value == {"x": 2}  # type: ignore[union-attr]

    def test_last_put_wins(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.batch(
            [
                PutOp(("a",), "k", {"x": 1}),
                PutOp(("a",), "k", {"x": 2}),
                PutOp(("a",), "k", None),
                PutOp(("a",), "k", {"x": 4}),
            ]
        )
        writes_sent = [r for r in flux.requests if not r["path"].endswith("_search")]
        assert len(writes_sent) == 1
        assert store.get(("a",), "k").value == {"x": 4}  # type: ignore[union-attr]

    def test_gets_share_one_lookup(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a",), "k1", {"x": 1})
        store.put(("b",), "k2", {"x": 2})
        before = len(flux.requests)
        results = store.batch([GetOp(("a",), "k1"), GetOp(("b",), "k2"), GetOp(("c",), "k3")])
        assert len(flux.requests) == before + 1
        assert [r.value if r else None for r in results] == [{"x": 1}, {"x": 2}, None]  # type: ignore[union-attr]

    def test_many_puts_are_looked_up_in_chunks(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.batch([PutOp(("a",), f"k{i}", {"i": i}) for i in range(60)])
        lookups = [r for r in flux.requests if r["path"].endswith("_search")]
        assert len(lookups) == 3
        assert len(lookups[0]["body"]["where"]["$"]["any_of"]) == 50
        assert len(flux.records) == 60


class TestAsync:
    async def test_abatch_with_the_async_client(self, flux: FakeFlux) -> None:
        store = FoxNoseStore(async_client=_async_client(flux), collection_path="memories")
        await store.aput(("a",), "k", {"x": 1})
        item = await store.aget(("a",), "k")
        assert item is not None and item.value == {"x": 1}
        assert [i.key for i in await store.asearch(("a",))] == ["k"]
        assert await store.alist_namespaces() == [("a",)]
        await store.adelete(("a",), "k")
        assert await store.aget(("a",), "k") is None

    async def test_abatch_with_only_the_sync_client(self, store: FoxNoseStore) -> None:
        await store.aput(("a",), "k", {"x": 1})
        item = await store.aget(("a",), "k")
        assert item is not None and item.value == {"x": 1}

    async def test_async_conflict_path(self, flux: FakeFlux) -> None:
        store = FoxNoseStore(async_client=_async_client(flux), collection_path="memories")
        flux.external_ids[external_id(("a",), "k")] = "held"
        with pytest.raises(FoxNoseStoreError, match="cannot be read"):
            await store.aput(("a",), "k", {"x": 1})


# --- trust ----------------------------------------------------------------------------


class TestTrust:
    def test_items_carry_trust(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a",), "k", {"x": 1})
        flux.trust = TRUST
        item = store.get(("a",), "k")
        assert item is not None
        assert item.trust == TRUST  # type: ignore[attr-defined]
        assert item.untrusted is True  # type: ignore[attr-defined]
        assert item.untrusted_fields == ["text", "value"]  # type: ignore[attr-defined]
        assert item.dict()["untrusted"] is True
        (hit,) = store.search(("a",))
        assert hit.dict()["untrusted_fields"] == ["text", "value"]

    def test_no_trust_no_keys(self, store: FoxNoseStore) -> None:
        store.put(("a",), "k", {"x": 1})
        item = store.get(("a",), "k")
        assert item is not None
        assert item.untrusted is None  # type: ignore[attr-defined]
        assert set(item.dict()) == {"namespace", "key", "value", "created_at", "updated_at"}

    def test_malformed_trust_is_untrusted(self, store: FoxNoseStore, flux: FakeFlux) -> None:
        store.put(("a",), "k", {"x": 1})
        flux.trust = {"version": "one"}
        item = store.get(("a",), "k")
        assert item is not None and item.untrusted is True  # type: ignore[attr-defined]


# --- parity with InMemoryStore ----------------------------------------------------------


def _scenario(store: Any) -> list[Any]:
    # InMemoryStore keeps listing a namespace after its last item is deleted;
    # FoxNoseStore (like the Postgres store) does not, so every namespace here keeps
    # at least one item.
    out: list[Any] = []
    store.put(("users", "u1", "mem"), "a", {"kind": "food", "n": 1, "tags": ["x"], "z": None})
    store.put(("users", "u1", "mem"), "b", {"kind": "place", "n": 5, "nested": {"c": 1}})
    store.put(("users", "u2", "mem"), "a", {"kind": "food", "n": 3})
    store.put(("users", "u2", "mem"), "b", {"kind": "drink", "n": 4})
    store.put(("other",), "q", {"n": 9})
    store.put(("users", "u1", "mem"), "b", {"kind": "place", "n": 6, "nested": {"c": 2}})
    store.delete(("users", "u2", "mem"), "a")
    store.delete(("users", "u2", "mem"), "missing")
    out.append(store.get(("users", "u1", "mem"), "a").value)
    out.append(store.get(("users", "u2", "mem"), "a"))
    for flt in [
        None,
        {"kind": "food"},
        {"n": {"$gt": 2}},
        {"n": {"$gte": 1, "$lt": 6}},
        {"kind": {"$ne": "food"}},
        {"tags": ["x"]},
        {"nested": {"c": 2}},
        {"z": None},
        {"missing": None},
    ]:
        found = store.search(("users",), filter=flt)
        out.append(sorted((i.namespace, i.key) for i in found))
    out.append(sorted(i.key for i in store.search((), filter={"n": {"$lte": 9}})))
    out.append(store.list_namespaces())
    out.append(store.list_namespaces(prefix=("users",), max_depth=2))
    out.append(store.list_namespaces(suffix=("mem",)))
    return out


def test_parity_with_in_memory_store(flux: FakeFlux) -> None:
    from langgraph.store.memory import InMemoryStore

    expected = _scenario(InMemoryStore())
    assert _scenario(make_store(flux, filter_fields=["kind", "n"])) == expected
    assert _scenario(make_store(FakeFlux())) == expected


def test_intentional_differences_from_in_memory_store(flux: FakeFlux) -> None:
    from langgraph.store.memory import InMemoryStore

    memory, store = InMemoryStore(), make_store(flux)
    for s in (memory, store):
        s.put(("a",), "flag", {"v": True})
        s.put(("a",), "none", {"v": None})
    # equality is type-sensitive here; InMemoryStore uses Python ==, where True == 1
    assert [i.key for i in memory.search(("a",), filter={"v": 1})] == ["flag"]
    assert store.search(("a",), filter={"v": 1}) == []
    # a range operator on a non-number does not match here; InMemoryStore raises
    with pytest.raises(TypeError):
        memory.search(("a",), filter={"v": {"$gt": 0}})
    assert store.search(("a",), filter={"v": {"$gt": 0}}) == []
    # $in / $nin are accepted here (as by the JS InMemoryStore); Python's raises
    with pytest.raises(ValueError):
        memory.search(("a",), filter={"v": {"$in": [True]}})
    assert [i.key for i in store.search(("a",), filter={"v": {"$in": [True]}})] == ["flag"]


def test_parity_async(flux: FakeFlux) -> None:
    from langgraph.store.memory import InMemoryStore

    async def run(store: Any) -> list[Any]:
        await store.aput(("a",), "k", {"x": [1, None]})
        await store.aput(("a", "b"), "k", {"x": 2})
        await store.aput(("a",), "k2", {"x": 3})
        await store.adelete(("a",), "k")
        return [
            await store.aget(("a",), "k"),
            sorted(i.value["x"] for i in await store.asearch(("a",))),
            await store.alist_namespaces(),
        ]

    store = FoxNoseStore(async_client=_async_client(flux), collection_path="memories")
    assert asyncio.run(run(store)) == asyncio.run(run(InMemoryStore()))


# --- schema check, concurrency, paging --------------------------------------------------


def _retype(schema: dict[str, Any], field: str, x_type: str | None) -> None:
    prop = schema["json_schema"]["properties"][field]
    if x_type is None:
        prop.pop("x-type")
    else:
        prop["x-type"] = x_type


def _localize(schema: dict[str, Any], field: str) -> None:
    schema["json_schema"]["properties"][field]["x-localizable"] = True


class TestSchemaCheck:
    def test_passes_on_the_docs_schema(self, flux: FakeFlux) -> None:
        store = make_store(flux, check_schema=True, filter_fields=["kind", "n"])
        store.put(("a",), "k", {"x": 1})
        store.get(("a",), "k")
        schema_reads = [r for r in flux.requests if r["path"].endswith("_schema")]
        assert len(schema_reads) == 1  # once per store
        assert flux.requests[0]["method"] == "GET"

    def test_no_request_for_an_empty_batch(self, flux: FakeFlux) -> None:
        assert make_store(flux, check_schema=True).batch([]) == []
        assert flux.requests == []

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (lambda s: s.update(actions=["get_many", "create", "update"]), "get_one"),
            (lambda s: s.update(actions=["get_one", "create", "update"]), "get_many"),
            (lambda s: s.update(actions=["get_one", "get_many", "update"]), "allow create"),
            (lambda s: s.update(actions=["get_one", "get_many", "create"]), "allow update"),
            (lambda s: s["filterable_fields"].remove("namespace"), "'namespace' is not a filt"),
            (lambda s: s["filterable_fields"].remove("key"), "'key' is not a filterable"),
            (lambda s: s["json_schema"]["properties"].pop("value"), "'value' is not a field"),
            (lambda s: s["json_schema"]["properties"].pop("text"), "'text' is not a field"),
            (lambda s: s["searchable_fields"].remove("text"), "'text' is not searchable"),
            (lambda s: s["filterable_fields"].remove("kind"), "filter field 'kind'"),
            (lambda s: s["json_schema"]["required"].append("value"), "'value' is required"),
            (lambda s: s["json_schema"]["required"].append("text"), "'text' is required"),
            (lambda s: s["json_schema"]["required"].append("kind"), "'kind' is required"),
            (lambda s: _retype(s, "value", "text"), "'value' must be a json field, not text"),
            (lambda s: _retype(s, "namespace", "json"), "'namespace' must be a string field"),
            (lambda s: _retype(s, "key", "integer"), "'key' must be a string field"),
            (lambda s: _retype(s, "text", "json"), "'text' must be a string or text field"),
            (lambda s: _retype(s, "kind", "string[]"), "'kind' must be a string, text, number"),
            (lambda s: _retype(s, "kind", None), "'kind' must be .* not untyped"),
            (lambda s: _localize(s, "namespace"), "'namespace' must not be localizable"),
            (lambda s: _localize(s, "text"), "'text' must not be localizable"),
            (lambda s: _localize(s, "kind"), "'kind' must not be localizable"),
            (lambda s: s["json_schema"]["properties"].pop("key"), "'key' is not a field"),
            (lambda s: s["json_schema"]["properties"].pop("kind"), "filter field 'kind' is not a"),
        ],
    )
    def test_each_problem_is_reported(self, flux: FakeFlux, change: Any, message: str) -> None:
        schema = flux.schema()
        change(schema)
        flux.schema_override = schema
        store = make_store(flux, check_schema=True, filter_fields=["kind"])
        with pytest.raises(FoxNoseStoreError, match=message):
            store.get(("a",), "k")
        assert [r["method"] for r in flux.requests] == ["GET"]

    def test_search_fields_are_checked(self, flux: FakeFlux) -> None:
        store = make_store(flux, check_schema=True, filter_fields=["n"], search_fields=["n"])
        with pytest.raises(FoxNoseStoreError, match="'n' must be a string or text field"):
            store.get(("a",), "k")
        schema = flux.schema()
        schema["searchable_fields"].remove("kind")
        flux.schema_override = schema
        store = make_store(flux, check_schema=True, filter_fields=["kind"], search_fields=["kind"])
        with pytest.raises(FoxNoseStoreError, match="'kind' is not searchable"):
            store.get(("a",), "k")

    def test_mirror_values_must_fit_the_declared_type(self, flux: FakeFlux) -> None:
        store = make_store(flux, check_schema=True, filter_fields=["kind", "n"])
        for bad in ({"n": "five"}, {"n": True}, {"kind": 3}, {"kind": ["a"]}, {"n": {"a": 1}}):
            with pytest.raises(ValueError, match="filter_fields"):
                store.batch([GetOp(("a",), "k"), PutOp(("a",), "k", bad)])
        # the schema read only: no lookup, no write
        assert [r["method"] for r in flux.requests] == ["GET"]
        store.put(("a",), "k", {"n": 2.5, "kind": None})
        data = next(iter(flux.records.values()))["data"]
        assert data["n"] == 2.5
        assert "kind" not in data  # a null or missing key leaves the mirror empty
        assert data["value"] == {"n": 2.5, "kind": None}

    def test_an_integer_mirror_gets_an_integer(self, flux: FakeFlux) -> None:
        schema = flux.schema()
        _retype(schema, "n", "integer")
        flux.schema_override = schema
        store = make_store(flux, check_schema=True, filter_fields=["n"])
        with pytest.raises(ValueError, match="integer"):
            store.put(("a",), "k", {"n": 2.5})
        store.put(("a",), "k", {"n": 2.0})
        data = next(iter(flux.records.values()))["data"]
        assert data["n"] == 2
        assert isinstance(data["n"], int)

    def test_without_the_check_a_mirror_takes_any_scalar(self, flux: FakeFlux) -> None:
        store = make_store(flux, filter_fields=["kind"])
        store.put(("a",), "k", {"kind": 1})
        with pytest.raises(ValueError, match="string, number or boolean"):
            store.put(("a",), "k", {"kind": ["a"]})

    def test_a_failed_check_is_repeated(self, flux: FakeFlux) -> None:
        flux.schema_override = {"actions": []}
        store = make_store(flux, check_schema=True)
        with pytest.raises(FoxNoseStoreError):
            store.get(("a",), "k")
        flux.schema_override = None
        assert store.get(("a",), "k") is None


class TestConcurrency:
    def test_last_write_wins(self, flux: FakeFlux) -> None:
        one, two = make_store(flux), make_store(flux)
        one.put(("a",), "k", {"by": "one"})
        two.put(("a",), "k", {"by": "two"})
        assert one.get(("a",), "k").value == {"by": "two"}  # type: ignore[union-attr]
        one.delete(("a",), "k")
        assert two.get(("a",), "k") is None
        two.put(("a",), "k", {"by": "two again"})
        assert one.get(("a",), "k").value == {"by": "two again"}  # type: ignore[union-attr]
        assert len(flux.records) == 1

    def test_update_between_pages_neither_skips_nor_repeats(self, flux: FakeFlux) -> None:
        store = make_store(flux)
        for i in range(150):
            flux.insert({"namespace": "a.", "key": f"k{i:03d}", "value": {"i": i}})
        original = flux._search
        calls = 0

        def update_after_first_page(body: dict[str, Any], token: str | None) -> httpx.Response:
            nonlocal calls
            response = original(body, token)
            calls += 1
            if calls == 1:
                store.put(("a",), "k000", {"i": 0, "touched": True})
            return response

        flux._search = update_after_first_page  # type: ignore[method-assign]
        found = store.search(("a",), filter={"i": {"$gte": 0}}, limit=150)
        assert sorted(i.key for i in found) == [f"k{i:03d}" for i in range(150)]
        assert len(found) == 150

    def test_lookup_refuses_an_incomplete_answer(self, flux: FakeFlux) -> None:
        store = make_store(flux)
        for _ in range(101):
            flux.insert({"namespace": "a.", "key": "k", "value": {}})
        with pytest.raises(FoxNoseStoreError, match="duplicate"):
            store.get(("a",), "k")
