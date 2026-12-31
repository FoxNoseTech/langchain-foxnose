"""An in-process Flux for FoxNoseStore tests, served through httpx.MockTransport.

It keeps records in memory and answers the three routes the store uses with the
shapes Flux sends: ``POST {collection}/_search`` (the ``where`` subset the store
sends, ``find_text``/``vector_search`` as a substring match, ``limit`` and ``next``
cursor tokens), ``POST {collection}/`` (create, ``key`` = external id, 409
``external_id_conflict`` on reuse) and ``PUT {collection}/{key}/`` (full replace).
"""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from tests.conftest import WIRE_BASE_URL

_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _cmp(op: str, left: Any, right: Any) -> bool:
    if op == "eq":
        return left == right and left is not None
    if op == "startswith":
        return isinstance(left, str) and left.startswith(right)
    if op in ("gt", "gte", "lt", "lte"):
        if not isinstance(left, (int, float)) or isinstance(left, bool):
            return False
        return {
            "gt": left > right,
            "gte": left >= right,
            "lt": left < right,
            "lte": left <= right,
        }[op]
    if op == "null":
        return (left is None) == bool(right)
    raise AssertionError(f"fake Flux does not implement operator {op!r}")


def _condition(data: dict[str, Any], cond: dict[str, Any]) -> bool:
    if "all_of" in cond:
        return all(_condition(data, c) for c in cond["all_of"])
    if "any_of" in cond:
        return any(_condition(data, c) for c in cond["any_of"])
    ((name, expected),) = cond.items()
    field, op = name.rsplit("__", 1)
    negate = op.startswith("not_")
    if negate:
        op = op[4:]
    value = data.get(field)
    result = _cmp(op, value, expected)
    if negate:
        # SQL: a negated comparison does not match a NULL field
        return value is not None and not result
    return result


def _prop(json_type: str, x_type: str) -> dict[str, Any]:
    """A ``_schema`` property as core writes it for a non-localizable field."""
    return {"type": json_type, "x-type": x_type, "x-localizable": False, "x-searchable": True}


class FakeFlux:
    """Records plus the request log; ``transport`` plugs into an SDK client."""

    def __init__(
        self,
        *,
        api: str = "api",
        collection: str = "memories",
        get_one: bool = True,
        held: bool = False,
    ) -> None:
        self.prefix = f"/{api}/{collection}/"
        self.records: dict[str, dict[str, Any]] = {}
        self.external_ids: dict[str, str] = {}
        self.requests: list[dict[str, Any]] = []
        self.get_one = get_one
        self.held = held
        self.trust: dict[str, Any] | None = None
        self.schema_override: dict[str, Any] | None = None
        self._ids = itertools.count(1)
        self._clock = itertools.count(1)
        self.transport = httpx.MockTransport(self._handle)
        self.fail_next: list[httpx.Response] = []

    # -- helpers for tests ------------------------------------------------------------

    def _now(self) -> str:
        return (_EPOCH + timedelta(seconds=next(self._clock))).isoformat().replace("+00:00", "Z")

    def insert(self, data: dict[str, Any], external_id: str | None = None) -> str:
        key = f"r{next(self._ids):04d}"
        now = self._now()
        self.records[key] = {"key": key, "created_at": now, "updated_at": now, "data": data}
        if external_id is not None:
            self.external_ids[external_id] = key
        return key

    def schema(self) -> dict[str, Any]:
        """A ``_schema`` answer for the docs' memory collection plus two mirrors."""
        if self.schema_override is not None:
            return self.schema_override
        return {
            "json_schema": {
                "type": "object",
                "required": ["namespace", "key"],
                "properties": {
                    "namespace": _prop("string", "string"),
                    "key": _prop("string", "string"),
                    "value": {**_prop("object", "json"), "additionalProperties": True},
                    "text": _prop("string", "text"),
                    "content": _prop("string", "text"),
                    "kind": _prop("string", "string"),
                    "n": _prop("number", "number"),
                },
            },
            "searchable_fields": ["content", "key", "kind", "n", "namespace", "text"],
            "non_searchable_fields": ["value"],
            "filterable_fields": ["key", "kind", "n", "namespace"],
            "actions": [*(["get_one"] if self.get_one else []), "get_many", "create", "update"],
        }

    def data_of(self, key: str) -> dict[str, Any]:
        return self.records[key]["data"]

    # -- routes -----------------------------------------------------------------------

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append(
            {
                "method": request.method,
                "path": request.url.path,
                "params": dict(request.url.params),
                "body": body,
            }
        )
        if self.fail_next:
            return self.fail_next.pop(0)
        path = request.url.path
        assert path.startswith(self.prefix), path
        rest = path[len(self.prefix) :]
        if request.method == "GET" and rest == "_schema":
            return httpx.Response(200, json=self.schema())
        if request.method == "POST" and rest == "_search":
            return self._search(body, request.url.params.get("next"))
        if request.method == "POST" and rest == "":
            return self._create(body)
        if request.method == "PUT" and rest.endswith("/") and rest.count("/") == 1:
            return self._update(rest[:-1], body)
        raise AssertionError(f"unexpected request {request.method} {path}")

    def _create(self, body: dict[str, Any]) -> httpx.Response:
        assert set(body) <= {"data", "key", "provenance"}, body
        ext = body.get("key")
        if ext is not None and ext in self.external_ids:
            return httpx.Response(
                409,
                json={
                    "error_code": "external_id_conflict",
                    "message": "A resource with this external_id already exists",
                    "detail": None,
                },
            )
        key = self.insert(dict(body["data"]), ext)
        if self.held:
            self.records[key]["held"] = True
        return httpx.Response(
            201,
            json={
                "resource_key": key,
                "revision_key": f"v{key}",
                "write_units": 1,
                "published": not self.held,
            },
        )

    def _update(self, key: str, body: dict[str, Any]) -> httpx.Response:
        assert set(body) <= {"data", "provenance"}, body
        record = self.records.get(key)
        if record is None:
            return httpx.Response(404, json={"error_code": "resource_not_found"})
        record["data"] = dict(body["data"])
        record["updated_at"] = self._now()
        return httpx.Response(
            200,
            json={"resource_key": key, "revision_key": "v", "write_units": 1, "published": True},
        )

    def _search(self, body: dict[str, Any], token: str | None) -> httpx.Response:
        allowed = {"where", "limit", "search_mode", "find_text", "vector_search", "sort"}
        assert set(body) <= allowed, body
        mode = body.get("search_mode", "text")
        if mode == "hybrid":
            assert "find_text" in body and "vector_search" in body
        if mode == "vector":
            assert "vector_search" in body and "find_text" not in body
            assert len(body["vector_search"]["query"]) >= 3
        where = body.get("where") or {}
        rows = [r for r in self.records.values() if not r.get("held")]
        if where:
            rows = [r for r in rows if _condition(r["data"], where["$"])]
        query = None
        fields: list[str] = []
        if "find_text" in body:
            query, fields = body["find_text"]["query"], body["find_text"]["fields"]
        elif "vector_search" in body:
            query, fields = body["vector_search"]["query"], body["vector_search"]["fields"]
        scores: dict[str, float] = {}
        if query is not None:
            ranked = []
            for r in rows:
                text = " ".join(str(r["data"].get(f) or "") for f in fields).lower()
                hits = sum(1 for word in query.lower().split() if word in text)
                if hits:
                    scores[r["key"]] = hits / max(1, len(query.split()))
                    ranked.append(r)
            rows = sorted(ranked, key=lambda r: -scores[r["key"]])
        limit = min(int(body.get("limit") or 100), 100)
        start = int(token) if token else 0
        page = rows[start : start + limit]
        has_more = query is None and start + limit < len(rows)
        results = []
        for r in page:
            sys_block: dict[str, Any] = {
                "key": r["key"],
                "folder": "f1",
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "relevance": scores.get(r["key"]),
            }
            if self.trust is not None:
                sys_block["trust"] = self.trust
            result: dict[str, Any] = {"_sys": sys_block}
            if self.get_one:
                result["data"] = json.loads(json.dumps(r["data"]))
            results.append(result)
        next_url = (
            f"{WIRE_BASE_URL}{self.prefix}_search?limit={limit}&next={start + limit}"
            if has_more
            else None
        )
        return httpx.Response(
            200, json={"limit": limit, "next": next_url, "previous": None, "results": results}
        )
