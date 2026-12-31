"""LangGraph long-term memory in a FoxNose collection.

:class:`FoxNoseStore` implements LangGraph's :class:`~langgraph.store.base.BaseStore`
over the Flux API. Install it with the ``langgraph`` extra::

    pip install "langchain-foxnose[langgraph]"
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Generator, Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal

try:
    from langgraph.store.base import (
        BaseStore,
        GetOp,
        InvalidNamespaceError,
        Item,
        ListNamespacesOp,
        Op,
        PutOp,
        Result,
        SearchItem,
        SearchOp,
    )
    from langgraph.store.base.embed import get_text_at_path
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "FoxNoseStore needs LangGraph. Install it with: pip install 'langchain-foxnose[langgraph]'"
    ) from exc

from foxnose_sdk.errors import ExternalIdConflict

from langchain_foxnose._store_logic import (
    RETIRED_PREFIX,
    InvalidValueError,
    MalformedCursorError,
    decode_namespace,
    encode_namespace,
    external_id,
    extract_text,
    literal_prefix,
    matches_filter,
    mirror_types,
    mirror_value,
    next_token,
    pushdown_conditions,
    schema_problems,
    select_namespaces,
    to_json,
    validate_filter,
    validate_value,
)
from langchain_foxnose._trust import trust_metadata

try:
    from foxnose_sdk.flux import AsyncFluxClient, FluxClient
except ImportError:  # pragma: no cover
    FluxClient = None  # type: ignore[assignment,misc]
    AsyncFluxClient = None  # type: ignore[assignment,misc]

__all__ = [
    "FoxNoseItem",
    "FoxNoseSearchItem",
    "FoxNoseStore",
    "FoxNoseStoreError",
]

logger = logging.getLogger(__name__)

SearchModeName = Literal["hybrid", "vector", "text"]

#: Flux answers at most this many records per request, and ranked results are never
#: paged, so ``offset + limit`` of a search with a query cannot exceed it.
_PAGE = 100
#: Pairs per lookup request; with retired records included each pair is two conditions.
_LOOKUP_CHUNK = 25
#: Flux embeds queries of at least this many characters; shorter ones use text mode.
_MIN_VECTOR_QUERY = 3

# A request the store sends, yielded by the operation generators and executed by
# ``_call`` (sync) or ``_acall`` (async):
#   ("search", body, cursor_token | None)
#   ("create", data, external_id)
#   ("update", resource_key, data)
_Request = tuple[Any, ...]
_Plan = Generator[_Request, Any, Any]


class FoxNoseStoreError(RuntimeError):
    """The collection or its connection cannot serve a store operation as asked."""


_TRUST_SLOTS = ("trust", "untrusted", "untrusted_fields")


def _trust_dict(item: Any) -> dict[str, Any]:
    if item.trust is None and item.untrusted is None:
        return {}
    return {
        "trust": item.trust,
        "untrusted": item.untrusted,
        "untrusted_fields": list(item.untrusted_fields or []),
    }


class FoxNoseItem(Item):
    """An :class:`~langgraph.store.base.Item` with the record's trust metadata.

    ``trust``, ``untrusted`` and ``untrusted_fields`` mean what they mean in the
    Document metadata of :class:`~langchain_foxnose.FoxNoseRetriever`. They are
    ``None`` when the record carries no trust metadata, and then left out of
    :meth:`dict`.
    """

    __slots__ = _TRUST_SLOTS

    def __init__(
        self,
        *,
        trust: Any = None,
        untrusted: bool | None = None,
        untrusted_fields: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.trust = trust
        self.untrusted = untrusted
        self.untrusted_fields = untrusted_fields

    def dict(self) -> dict:
        return {**super().dict(), **_trust_dict(self)}


class FoxNoseSearchItem(SearchItem):
    """A :class:`~langgraph.store.base.SearchItem` with the record's trust metadata.

    See :class:`FoxNoseItem`.
    """

    __slots__ = _TRUST_SLOTS

    def __init__(
        self,
        *,
        trust: Any = None,
        untrusted: bool | None = None,
        untrusted_fields: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.trust = trust
        self.untrusted = untrusted
        self.untrusted_fields = untrusted_fields

    def dict(self) -> dict:
        return {**super().dict(), **_trust_dict(self)}


def _parse_time(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise FoxNoseStoreError(f"record timestamp is missing or not a string: {value!r}")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise FoxNoseStoreError(f"record timestamp is not an ISO 8601 time: {value!r}") from None


def _check_labels(namespace: Sequence[str]) -> None:
    for label in namespace:
        if not isinstance(label, str):
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. "
                f"Namespace labels must be strings, but got {type(label).__name__}."
            )
        if not label:
            raise InvalidNamespaceError(
                f"Namespace labels cannot be empty strings. Got {label!r} in {namespace}"
            )
        if "." in label:
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. "
                "Namespace labels cannot contain periods ('.')."
            )
        if "\x00" in label:
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. "
                "Namespace labels cannot contain NUL bytes ('\\x00')."
            )
        if ":" in label:
            # The JS package (and its InMemoryStore) refuse colons; refusing them here
            # too keeps every namespace readable from both packages.
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. "
                "Namespace labels cannot contain colons (':')."
            )
        if not _is_utf8(label):
            raise InvalidNamespaceError(
                f"Invalid namespace label {label!r} found in {namespace}. "
                "Namespace labels must be valid Unicode text (no lone surrogates)."
            )


def _is_utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _check_key(key: Any) -> None:
    if not isinstance(key, str):
        raise ValueError(f"key must be a string, got {type(key).__name__}")
    if not _is_utf8(key):
        raise ValueError(f"key {key!r} must be valid Unicode text (no lone surrogates)")


def _check_put_namespace(namespace: Sequence[str]) -> None:
    if not namespace:
        raise InvalidNamespaceError("Namespace cannot be empty.")
    _check_labels(namespace)
    if namespace[0] == "langgraph":
        raise InvalidNamespaceError(
            f'Root label for namespace cannot be "langgraph". Got: {tuple(namespace)}'
        )


def _takes_provenance(client: Any) -> bool:
    """Whether the client's writes accept ``provenance`` (foxnose-sdk 0.11+)."""
    try:
        return "provenance" in inspect.signature(client.create_resource).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def _check_field_name(option: str, name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{option} must be a non-empty string")
    if name.startswith("_"):
        raise ValueError(f"{option} cannot start with '_': {name!r}")
    return name


class FoxNoseStore(BaseStore):
    """LangGraph long-term memory stored in a FoxNose collection.

    Every item is one record of ``collection_path``. Its data holds the namespace,
    the key, the whole value in a ``json`` field, and optionally the text to search
    and copies ("mirrors") of value keys to filter on in Flux:

    =====================  ==================  ==========================================
    field (option)         FoxNose type        content
    =====================  ==================  ==========================================
    ``namespace_field``    string              namespace labels joined with ``.``, plus
                                               a trailing ``.``
    ``key_field``          string              the item key
    ``value_field``        json                the value, read back exactly as written
    ``text_field``         text, vectorizable  text taken from ``index_fields``
    ``filter_fields``      as the value        copies of those top-level value keys
    =====================  ==================  ==========================================

    The Flux API must allow ``get_one``, ``get_many``, ``create`` and ``update`` on the
    collection, and the key needs read, create and update access.

    ``delete`` retires the record instead of removing it: the record keeps its key,
    loses its value, and its namespace gets a leading ``.``, which hides it from every
    store operation. Earlier revisions keep the old value until revision retention
    removes them; erase a record permanently with the Management API or the
    dashboard. Putting the same namespace and key again revives the record.

    FoxNose has no record expiry, so TTL is not supported. With screened guardrails
    a write can be held for screening: the call succeeds and reads return the
    previous value until the write is released.

    Example:
        .. code-block:: python

            from foxnose_sdk.auth import SimpleKeyAuth
            from foxnose_sdk.flux import FluxClient
            from langchain_foxnose.store import FoxNoseStore

            store = FoxNoseStore(
                client=FluxClient(
                    base_url="https://<env_key>.fxns.io",
                    api_prefix="agent",
                    auth=SimpleKeyAuth("pk", "sk"),
                ),
                collection_path="memories",
            )
            store.put(("users", "u1", "memories"), "food", {"content": "Likes ramen"})
            store.search(("users", "u1"), query="what does the user eat?")

    Args:
        client: Synchronous :class:`~foxnose_sdk.flux.FluxClient`, used by ``batch``.
        async_client: Asynchronous :class:`~foxnose_sdk.flux.AsyncFluxClient`, used by
            ``abatch``. Without it ``abatch`` runs ``batch`` in a worker thread.
        collection_path: The collection that holds the items, e.g. ``"memories"`` or
            ``"users/<owner_key>/memories"``.
        namespace_field: String field for the namespace.
        key_field: String field for the item key.
        value_field: JSON field for the value.
        text_field: Text field that receives the text to search, or ``None`` to store
            none (then queries search ``search_fields``).
        index_fields: Paths of the value whose text goes into ``text_field``, in
            LangGraph's path syntax. ``["$"]`` (the default) is the whole value as
            JSON. ``put(..., index=[...])`` overrides it per item and
            ``index=False`` stores no text.
        filter_fields: Top-level value keys copied into record fields of the same name,
            so filters on them run in Flux as well as in the client.
        search_mode: How a ``query`` is searched: ``"hybrid"`` (default), ``"vector"``
            or ``"text"``. Queries shorter than 3 characters use ``"text"``.
        search_fields: Fields a query searches. Defaults to ``[text_field]``.
        similarity_threshold: Minimum similarity for vector and hybrid search; Flux's
            default applies when ``None``.
        provenance: Sent with every write, e.g.
            ``{"untrusted_fields": ["value", "text"], "source": "agent-memory"}``.
        max_scan: Most records one search without a query or one ``list_namespaces``
            reads before it raises :class:`FoxNoseStoreError`.
        check_schema: Read the collection's schema before the first operation and
            raise :class:`FoxNoseStoreError` if it cannot hold the store.
    """

    supports_ttl = False

    def __init__(
        self,
        *,
        client: Any = None,
        async_client: Any = None,
        collection_path: str,
        namespace_field: str = "namespace",
        key_field: str = "key",
        value_field: str = "value",
        text_field: str | None = "text",
        index_fields: Sequence[str] | None = None,
        filter_fields: Sequence[str] = (),
        search_mode: SearchModeName = "hybrid",
        search_fields: Sequence[str] | None = None,
        similarity_threshold: float | None = None,
        provenance: Mapping[str, Any] | None = None,
        max_scan: int = 2000,
        check_schema: bool = True,
    ) -> None:
        super().__init__()
        if client is None and async_client is None:
            raise ValueError("FoxNoseStore needs a client or an async_client")
        if not isinstance(collection_path, str) or not collection_path.strip("/ "):
            raise ValueError("collection_path must be a non-empty string")
        own = {
            "namespace_field": _check_field_name("namespace_field", namespace_field),
            "key_field": _check_field_name("key_field", key_field),
            "value_field": _check_field_name("value_field", value_field),
        }
        if text_field is not None:
            own["text_field"] = _check_field_name("text_field", text_field)
        if len(set(own.values())) != len(own):
            raise ValueError(f"the store's field names must be distinct: {own}")
        mirrors = [_check_field_name("filter_fields entry", f) for f in filter_fields]
        clash = sorted(set(mirrors) & set(own.values()))
        if clash:
            raise ValueError(f"filter_fields cannot reuse the store's own fields: {clash}")
        if len(set(mirrors)) != len(mirrors):
            raise ValueError("filter_fields has duplicates")
        if search_mode not in ("hybrid", "vector", "text"):
            raise ValueError(
                f"search_mode must be 'hybrid', 'vector' or 'text', got {search_mode!r}"
            )
        if index_fields is not None and (
            isinstance(index_fields, str) or not all(isinstance(p, str) for p in index_fields)
        ):
            raise ValueError("index_fields must be a list of paths")
        if search_fields is not None and (
            isinstance(search_fields, str) or not all(isinstance(f, str) for f in search_fields)
        ):
            raise ValueError("search_fields must be a list of field names")
        if search_fields is not None:
            written = {text_field, *mirrors} - {None}
            unwritten = [f for f in search_fields if f not in written]
            if unwritten:
                raise ValueError(
                    f"search_fields {unwritten} are not written by the store: each entry "
                    "must be text_field or a key in filter_fields"
                )
        if provenance is not None and not isinstance(provenance, Mapping):
            raise ValueError("provenance must be a mapping")
        if provenance is not None and not all(
            _takes_provenance(c) for c in (client, async_client) if c is not None
        ):
            raise ValueError("provenance needs foxnose-sdk 0.11 or later")
        if not isinstance(max_scan, int) or max_scan < 1:
            raise ValueError("max_scan must be a positive integer")

        self._client = client
        self._async_client = async_client
        self._path = collection_path
        self._ns_field = namespace_field
        self._key_field = key_field
        self._value_field = value_field
        self._text_field = text_field
        self._index_fields = list(index_fields) if index_fields is not None else ["$"]
        self._filter_fields = mirrors
        self._search_mode = search_mode
        self._search_fields = list(search_fields) if search_fields is not None else None
        self._similarity_threshold = similarity_threshold
        self._provenance = dict(provenance) if provenance is not None else None
        self._max_scan = max_scan
        self._schema_checked = not check_schema
        self._mirror_types: dict[str, str | None] = dict.fromkeys(mirrors)
        self._content_fields = {value_field, *mirrors}
        if text_field is not None:
            self._content_fields.add(text_field)

    # --- BaseStore -------------------------------------------------------------------

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Run operations with the sync client. Reads see the state before the writes."""
        if self._client is None:
            raise ValueError("FoxNoseStore.batch needs a sync client; use abatch")
        plan = self._batch_plan(list(ops))
        request: Any = None
        error: BaseException | None = None
        response: Any = None
        while True:
            try:
                request = plan.throw(error) if error is not None else plan.send(response)
            except StopIteration as done:
                return done.value  # type: ignore[no-any-return]
            error = None
            response = None
            try:
                response = self._call(request)
            except Exception as exc:
                error = exc

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Run operations with the async client (or ``batch`` in a worker thread)."""
        ops = list(ops)
        if self._async_client is None:
            return await asyncio.to_thread(self.batch, ops)
        plan = self._batch_plan(ops)
        error: BaseException | None = None
        response: Any = None
        while True:
            try:
                request = plan.throw(error) if error is not None else plan.send(response)
            except StopIteration as done:
                return done.value  # type: ignore[no-any-return]
            error = None
            response = None
            try:
                response = await self._acall(request)
            except Exception as exc:
                error = exc

    # --- transport -------------------------------------------------------------------

    def _write_kwargs(self) -> dict[str, Any]:
        return {"provenance": self._provenance} if self._provenance is not None else {}

    def _call(self, request: _Request) -> Any:
        client = self._client
        kind = request[0]
        if kind == "schema":
            return client.get_schema(self._path)
        if kind == "search":
            params = {"next": request[2]} if request[2] else None
            return client.search(self._path, body=request[1], params=params)
        if kind == "create":
            return client.create_resource(
                self._path, request[1], key=request[2], **self._write_kwargs()
            )
        return client.update_resource(self._path, request[1], request[2], **self._write_kwargs())

    async def _acall(self, request: _Request) -> Any:
        client = self._async_client
        kind = request[0]
        if kind == "schema":
            return await client.get_schema(self._path)
        if kind == "search":
            params = {"next": request[2]} if request[2] else None
            return await client.search(self._path, body=request[1], params=params)
        if kind == "create":
            return await client.create_resource(
                self._path, request[1], key=request[2], **self._write_kwargs()
            )
        return await client.update_resource(
            self._path, request[1], request[2], **self._write_kwargs()
        )

    # --- plans -----------------------------------------------------------------------

    def _batch_plan(self, ops: list[Op]) -> _Plan:
        for op in ops:
            self._validate_op(op)
        if not ops:
            return []
        if not self._schema_checked:
            schema = yield ("schema",)
            problems = schema_problems(
                schema,
                namespace_field=self._ns_field,
                key_field=self._key_field,
                value_field=self._value_field,
                text_field=self._text_field,
                search_fields=self._search_fields,
                filter_fields=self._filter_fields,
            )
            if problems:
                raise FoxNoseStoreError(
                    f"collection '{self._path}' cannot hold a FoxNoseStore: " + "; ".join(problems)
                )
            self._mirror_types = mirror_types(schema, self._filter_fields)
            self._schema_checked = True
        results: list[Result] = [None] * len(ops)

        # Every put's record is built before any read or write, so a value that
        # cannot be stored fails the whole batch without side effects.
        puts: dict[tuple[tuple[str, ...], str], PutOp] = {}
        for op in ops:
            if isinstance(op, PutOp):
                pair = (tuple(op.namespace), op.key)
                puts[pair] = op  # the last op wins, at the first op's position
        prepared = {
            pair: self._record_data(op) for pair, op in puts.items() if op.value is not None
        }

        gets = [(i, op) for i, op in enumerate(ops) if isinstance(op, GetOp)]
        if gets:
            found = yield from self._lookup(
                {(tuple(op.namespace), op.key) for _, op in gets}, include_retired=False
            )
            for i, op in gets:
                record = found.get((tuple(op.namespace), op.key))
                results[i] = self._to_item(record, FoxNoseItem) if record else None

        for i, op in enumerate(ops):
            if isinstance(op, SearchOp):
                results[i] = yield from self._search(op)
            elif isinstance(op, ListNamespacesOp):
                results[i] = yield from self._list_namespaces(op)

        if puts:
            existing = yield from self._lookup(set(puts), include_retired=True)
            for pair, op in puts.items():
                yield from self._apply_put(op, existing.get(pair), prepared.get(pair))
        return results

    def _validate_op(self, op: Op) -> None:
        if isinstance(op, GetOp):
            _check_labels(op.namespace)
            _check_key(op.key)
        elif isinstance(op, SearchOp):
            _check_labels(op.namespace_prefix)
            validate_filter(op.filter)
            if op.limit < 0 or op.offset < 0:
                raise ValueError("limit and offset cannot be negative")
        elif isinstance(op, ListNamespacesOp):
            for condition in op.match_conditions or ():
                _check_labels([p for p in condition.path if p != "*"])
                if condition.match_type not in ("prefix", "suffix"):
                    raise ValueError(f"Unsupported match type: {condition.match_type}")
            if op.limit < 0 or op.offset < 0:
                raise ValueError("limit and offset cannot be negative")
        elif isinstance(op, PutOp):
            if op.ttl is not None:
                raise NotImplementedError(
                    "TTL is not supported by FoxNoseStore: FoxNose records do not expire."
                )
            _check_key(op.key)
            if op.value is None:
                _check_labels(op.namespace)
            else:
                _check_put_namespace(op.namespace)
                try:
                    validate_value(op.value)
                except InvalidValueError as exc:
                    raise ValueError(str(exc)) from exc
                if op.index not in (None, False) and (
                    not isinstance(op.index, list) or not all(isinstance(p, str) for p in op.index)
                ):
                    raise ValueError("index must be False, None or a list of paths")
        else:
            raise ValueError(f"Unknown operation: {op!r}")

    def _where(self, conditions: list[dict[str, Any]]) -> dict[str, Any]:
        return {"$": {"all_of": conditions}}

    def _scope(self, prefix: Sequence[str]) -> dict[str, Any]:
        if prefix:
            return {f"{self._ns_field}__startswith": encode_namespace(prefix)}
        return {f"{self._ns_field}__not_startswith": RETIRED_PREFIX}

    def _lookup(
        self, pairs: set[tuple[tuple[str, ...], str]], *, include_retired: bool
    ) -> Generator[_Request, Any, dict[tuple[tuple[str, ...], str], Mapping[str, Any]]]:
        """Find the record of each (namespace, key); retired ones only when asked."""
        found: dict[tuple[tuple[str, ...], str], Mapping[str, Any]] = {}
        ordered = sorted(pairs)
        for start in range(0, len(ordered), _LOOKUP_CHUNK):
            chunk = ordered[start : start + _LOOKUP_CHUNK]
            alternatives: list[dict[str, Any]] = []
            wanted: dict[tuple[str, str], tuple[tuple[str, ...], str]] = {}
            for namespace, key in chunk:
                encoded = encode_namespace(namespace)
                forms = [encoded, RETIRED_PREFIX + encoded] if include_retired else [encoded]
                for form in forms:
                    wanted[(form, key)] = (namespace, key)
                    alternatives.append(
                        {
                            "all_of": [
                                {f"{self._ns_field}__eq": form},
                                {f"{self._key_field}__eq": key},
                            ]
                        }
                    )
            body = {"where": {"$": {"any_of": alternatives}}, "limit": _PAGE}
            response = yield ("search", body, None)
            records = self._records(response)
            if isinstance(response, Mapping) and response.get("next") is not None:
                raise FoxNoseStoreError(
                    f"more than {_PAGE} records match {len(chunk)} store items in "
                    f"'{self._path}'; the collection holds duplicate items"
                )
            by_pair: dict[tuple[tuple[str, ...], str], list[Mapping[str, Any]]] = {}
            for record in records:
                data = record["data"]
                origin = wanted.get((data.get(self._ns_field), data.get(self._key_field)))
                if origin is not None:
                    by_pair.setdefault(origin, []).append(record)
            for pair, matched in by_pair.items():
                if len(matched) > 1:
                    keys = sorted(str(r.get("_sys", {}).get("key")) for r in matched)
                    raise FoxNoseStoreError(
                        f"namespace {pair[0]} key {pair[1]!r} matches {len(matched)} records "
                        f"in '{self._path}' ({', '.join(keys)}); keep one and remove the rest"
                    )
                found[pair] = matched[0]
        return found

    def _records(self, response: Any) -> list[Mapping[str, Any]]:
        results = response.get("results") if isinstance(response, Mapping) else None
        if not isinstance(results, list):
            raise FoxNoseStoreError("Flux returned a search response without results")
        for record in results:
            if not isinstance(record, Mapping) or not isinstance(record.get("data"), Mapping):
                raise FoxNoseStoreError(
                    f"Flux returned records of '{self._path}' without data. The Flux API "
                    "must allow get_one as well as get_many on the collection."
                )
        return results

    def _next_page(
        self, response: Any, records: list[Mapping[str, Any]], seen: set[str]
    ) -> str | None:
        """The cursor of the next page, or ``None``; refuse a cursor that cannot end."""
        try:
            token = next_token(response) if isinstance(response, Mapping) else None
        except MalformedCursorError as exc:
            raise FoxNoseStoreError(f"'{self._path}': {exc}") from None
        if token is None:
            return None
        if not records or token in seen:
            raise FoxNoseStoreError(
                f"'{self._path}' returned a cursor that does not advance; the results "
                "would be incomplete"
            )
        seen.add(token)
        return token

    def _is_retired(self, record: Mapping[str, Any]) -> bool:
        encoded = record["data"].get(self._ns_field)
        return isinstance(encoded, str) and encoded.startswith(RETIRED_PREFIX)

    def _to_item(
        self, record: Mapping[str, Any], cls: type[Any], score: float | None = None
    ) -> Any:
        data = record["data"]
        sys_block = record.get("_sys") or {}
        value = data.get(self._value_field)
        if not isinstance(value, Mapping):
            raise FoxNoseStoreError(
                f"record {sys_block.get('key')} of '{self._path}' has no object in "
                f"'{self._value_field}'"
            )
        trust = trust_metadata(record, content_fields=self._content_fields) or {}
        kwargs: dict[str, Any] = {
            "namespace": decode_namespace(data[self._ns_field]),
            "key": data[self._key_field],
            "value": dict(value),
            "created_at": _parse_time(sys_block.get("created_at")),
            "updated_at": _parse_time(sys_block.get("updated_at")),
            **trust,
        }
        if cls is FoxNoseSearchItem:
            kwargs["score"] = score
        return cls(**kwargs)

    def _search(self, op: SearchOp) -> Generator[_Request, Any, list[SearchItem]]:
        if op.limit == 0:
            return []
        pushed, unmirrored, unsupported = pushdown_conditions(op.filter, self._mirror_types)
        complete = not unmirrored and not unsupported
        where = self._where([self._scope(op.namespace_prefix), *pushed])
        wanted = op.offset + op.limit
        if op.query is not None:
            if wanted > _PAGE:
                raise ValueError(f"offset + limit cannot exceed {_PAGE} for a search with a query")
            if unsupported:
                raise ValueError(
                    "a search with a query supports only filters that compare a key with "
                    "a string, number or boolean (a plain value or $eq) or with a number "
                    "($gt, $gte, $lt, $lte) of the key's field type; the conditions on "
                    f"{sorted(unsupported)} cannot run with a query. Search without a "
                    "query to use them"
                )
            if unmirrored:
                raise ValueError(
                    f"a search with a query can filter on {sorted(unmirrored)} only if "
                    "the keys are listed in filter_fields (with a field of the same name "
                    "in the collection)"
                )
            response = yield ("search", self._query_body(op.query, where, wanted), None)
            items = [
                self._to_item(r, FoxNoseSearchItem, score=(r.get("_sys") or {}).get("relevance"))
                for r in self._records(response)
                if not self._is_retired(r)
            ]
            items = [i for i in items if matches_filter(i.value, op.filter)]
            return items[op.offset : wanted]

        matches: list[SearchItem] = []
        token: str | None = None
        scanned = 0
        page = min(_PAGE, wanted) if complete else _PAGE
        tokens: set[str] = set()
        while True:
            # Never ask for more than the scan budget has left, so at most max_scan
            # records are read.
            body = {"where": where, "limit": min(page, self._max_scan - scanned)}
            response = yield ("search", body, token)
            records = self._records(response)
            scanned += len(records)
            for record in records:
                if self._is_retired(record):
                    continue
                item = self._to_item(record, FoxNoseSearchItem)
                if matches_filter(item.value, op.filter):
                    matches.append(item)
            if len(matches) >= wanted:
                break
            token = self._next_page(response, records, tokens)
            if token is None:
                break
            if scanned >= self._max_scan:
                raise FoxNoseStoreError(
                    f"search read {scanned} records of '{self._path}' (max_scan) without "
                    "finding enough matches; narrow the namespace, list the filtered keys "
                    "in filter_fields, or raise max_scan"
                )
        return matches[op.offset : wanted]

    def _query_body(self, query: str, where: dict[str, Any], size: int) -> dict[str, Any]:
        fields = self._search_fields
        if fields is None:
            if self._text_field is None:
                raise ValueError(
                    "a search with a query needs text_field or search_fields on the store"
                )
            fields = [self._text_field]
        mode = self._search_mode
        if len(query) < _MIN_VECTOR_QUERY:
            mode = "text"
        body: dict[str, Any] = {"search_mode": mode, "where": where, "limit": size}
        if mode in ("text", "hybrid"):
            body["find_text"] = {"query": query, "fields": list(fields)}
        if mode in ("vector", "hybrid"):
            vector: dict[str, Any] = {"query": query, "fields": list(fields), "top_k": size}
            if self._similarity_threshold is not None:
                vector["similarity_threshold"] = self._similarity_threshold
            body["vector_search"] = vector
        return body

    def _list_namespaces(
        self, op: ListNamespacesOp
    ) -> Generator[_Request, Any, list[tuple[str, ...]]]:
        conditions = [(c.match_type, tuple(c.path)) for c in op.match_conditions or ()]
        prefix: tuple[str, ...] = ()
        for match_type, path in conditions:
            if match_type == "prefix":
                candidate = literal_prefix(path)
                if len(candidate) > len(prefix):
                    prefix = candidate
        where = self._where([self._scope(prefix)])
        if op.limit == 0:
            return []
        seen: set[tuple[str, ...]] = set()
        tokens: set[str] = set()
        token: str | None = None
        scanned = 0
        while True:
            limit = min(_PAGE, self._max_scan - scanned)
            response = yield ("search", {"where": where, "limit": limit}, token)
            records = self._records(response)
            scanned += len(records)
            for record in records:
                encoded = record["data"].get(self._ns_field)
                if isinstance(encoded, str) and encoded and not encoded.startswith(RETIRED_PREFIX):
                    seen.add(decode_namespace(encoded))
            token = self._next_page(response, records, tokens)
            if token is None:
                break
            if scanned >= self._max_scan:
                raise FoxNoseStoreError(
                    f"list_namespaces read {scanned} records of '{self._path}' (max_scan); "
                    "pass a longer prefix or raise max_scan"
                )
        return select_namespaces(seen, conditions, op.max_depth, op.limit, op.offset)

    def _record_data(self, op: PutOp) -> dict[str, Any]:
        try:
            return self._build_record_data(op)
        except InvalidValueError as exc:
            raise ValueError(str(exc)) from exc

    def _build_record_data(self, op: PutOp) -> dict[str, Any]:
        value = to_json(validate_value(op.value))
        data: dict[str, Any] = {
            self._ns_field: encode_namespace(op.namespace),
            self._key_field: op.key,
            self._value_field: value,
        }
        if self._text_field is not None and op.index is not False:
            paths = op.index if isinstance(op.index, list) else self._index_fields
            text = extract_text(value, paths, get_text_at_path)
            if text:
                data[self._text_field] = text
        for field in self._filter_fields:
            # A missing or null key leaves the mirror empty.
            if value.get(field) is not None:
                data[field] = mirror_value(field, value[field], self._mirror_types[field])
        return data

    def _apply_put(
        self, op: PutOp, record: Mapping[str, Any] | None, data: dict[str, Any] | None
    ) -> Generator[_Request, Any, None]:
        namespace = tuple(op.namespace)
        if data is None:
            if record is None or self._is_retired(record):
                return
            retired = {
                self._ns_field: RETIRED_PREFIX + encode_namespace(namespace),
                self._key_field: op.key,
            }
            yield ("update", record["_sys"]["key"], retired)
            return

        if record is not None:
            response = yield ("update", record["_sys"]["key"], data)
        else:
            try:
                response = yield ("create", data, external_id(namespace, op.key))
            except ExternalIdConflict:
                again = yield from self._lookup({(namespace, op.key)}, include_retired=True)
                record = again.get((namespace, op.key))
                if record is None:
                    raise FoxNoseStoreError(
                        f"namespace {namespace} key {op.key!r} already exists in "
                        f"'{self._path}' but cannot be read: a write to it may be held "
                        "for screening or not yet published"
                    ) from None
                response = yield ("update", record["_sys"]["key"], data)
        if isinstance(response, Mapping) and response.get("published") is False:
            logger.info(
                "FoxNoseStore: write to namespace %s key %r is held for screening; "
                "reads return the previous value until it is released",
                namespace,
                op.key,
            )
