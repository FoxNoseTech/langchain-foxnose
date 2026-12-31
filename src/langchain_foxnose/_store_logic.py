"""Pure helpers of :mod:`langchain_foxnose.store`: no I/O, no LangGraph imports.

The JS package (``@foxnose/langchain/store``) implements the same functions; the
namespace encoding and the external id must stay byte-for-byte identical so both
packages can share one collection.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import parse_qs, urlsplit

#: The largest integer both Python and JS hold exactly (``Number.MAX_SAFE_INTEGER``).
MAX_SAFE_INTEGER = 2**53 - 1

#: First character of a retired record's namespace. A live namespace string never
#: starts with it: its first label is non-empty and contains no ".".
RETIRED_PREFIX = "."

_FILTER_OPERATORS = ("$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin")
_PUSHDOWN_RANGE = {"$gt": "gt", "$gte": "gte", "$lt": "lt", "$lte": "lte"}


class InvalidValueError(ValueError):
    """A value the store cannot write as given."""


def encode_namespace(namespace: Sequence[str]) -> str:
    """``("users", "u1")`` -> ``"users.u1."``; ``()`` -> ``""``."""
    return "".join(f"{label}." for label in namespace)


def decode_namespace(encoded: str) -> tuple[str, ...]:
    """Inverse of :func:`encode_namespace` for a live namespace string."""
    if not encoded.endswith("."):
        raise ValueError(f"not a store namespace: {encoded!r}")
    return tuple(encoded[:-1].split("."))


def external_id(namespace: Sequence[str], key: str) -> str:
    """The deduplication id sent as the record ``key`` on create."""
    raw = (encode_namespace(namespace) + "\x00" + key).encode("utf-8")
    return "lg:" + hashlib.sha256(raw).hexdigest()


def validate_value(value: Any) -> dict[str, Any]:
    """Check that ``value`` is a JSON object the store can write; return it as a dict."""
    if not isinstance(value, Mapping):
        raise InvalidValueError(f"value must be a mapping, got {type(value).__name__}")
    _check_json(value, "value")
    return dict(value)


def _check_json(obj: Any, where: str) -> None:
    if obj is None or isinstance(obj, (str, bool)):
        return
    if isinstance(obj, int):
        if abs(obj) > MAX_SAFE_INTEGER:
            raise InvalidValueError(
                f"{where} is {obj}, beyond the integers JSON readers such as JS hold "
                f"exactly (+/-{MAX_SAFE_INTEGER}); store it as a string"
            )
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise InvalidValueError(f"{where} is {obj!r}; JSON has no NaN or Infinity")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise InvalidValueError(f"{where} has a non-string key {k!r}")
            _check_json(v, f"{where}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_json(v, f"{where}[{i}]")
        return
    raise InvalidValueError(f"{where} is a {type(obj).__name__}, which is not JSON")


def to_json(value: Any) -> Any:
    """A JSON-native copy (tuples become lists), as it will be stored."""
    return json.loads(json.dumps(value, allow_nan=False))


# --- filter -------------------------------------------------------------------------


def validate_filter(filter: Mapping[str, Any] | None) -> None:
    """Raise ``ValueError`` for an operator LangGraph does not define."""
    if not filter:
        return
    for value in filter.values():
        _validate_filter_value(value)
    try:
        _check_json(dict(filter), "filter")
    except InvalidValueError as exc:
        raise ValueError(str(exc)) from exc


def _validate_filter_value(value: Any) -> None:
    if isinstance(value, Mapping):
        if any(isinstance(k, str) and k.startswith("$") for k in value):
            for op, operand in value.items():
                if op not in _FILTER_OPERATORS:
                    raise ValueError(f"Unsupported filter operator: {op}")
                if op in ("$in", "$nin") and not isinstance(operand, (list, tuple)):
                    raise ValueError(f"{op} needs a list, got {type(operand).__name__}")
        else:
            for v in value.values():
                _validate_filter_value(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _validate_filter_value(v)


def matches_filter(value: Mapping[str, Any], filter: Mapping[str, Any] | None) -> bool:
    """LangGraph's filter semantics (``InMemoryStore``), applied to one value."""
    if not filter:
        return True
    return all(compare_values(value.get(k), v) for k, v in filter.items())


def compare_values(item_value: Any, filter_value: Any) -> bool:
    """``InMemoryStore``'s comparison, with :func:`json_equal` for equality."""
    if isinstance(filter_value, Mapping):
        if any(isinstance(k, str) and k.startswith("$") for k in filter_value):
            return all(
                _apply_operator(item_value, op, op_value) for op, op_value in filter_value.items()
            )
        if not isinstance(item_value, Mapping):
            return False
        return all(compare_values(item_value.get(k), v) for k, v in filter_value.items())
    if isinstance(filter_value, (list, tuple)):
        return (
            isinstance(item_value, (list, tuple))
            and len(item_value) == len(filter_value)
            and all(
                compare_values(iv, fv) for iv, fv in zip(item_value, filter_value, strict=False)
            )
        )
    return json_equal(item_value, filter_value)


def json_equal(a: Any, b: Any) -> bool:
    """Equality of two JSON values, the same in Python and JS.

    A boolean equals only a boolean (``True`` is not ``1``); numbers compare by value
    (``1`` equals ``1.0``); strings, ``None``, lists (in order) and objects (same
    keys) compare structurally.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_number(a) or _is_number(b):
        return _is_number(a) and _is_number(b) and float(a) == float(b)
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(json_equal(a[k], b[k]) for k in a)
    return False


def _apply_operator(value: Any, operator: str, op_value: Any) -> bool:
    if operator == "$eq":
        return json_equal(value, op_value)
    if operator == "$ne":
        return not json_equal(value, op_value)
    if operator == "$in":
        return any(json_equal(value, v) for v in op_value)
    if operator == "$nin":
        return not any(json_equal(value, v) for v in op_value)
    if operator in _PUSHDOWN_RANGE:
        # InMemoryStore converts with float() and raises on None; here a value that is
        # not a number simply does not match, in Python and JS alike.
        if not (_is_number(value) and _is_number(op_value)):
            return False
        left, right = float(value), float(op_value)
        if operator == "$gt":
            return left > right
        if operator == "$gte":
            return left >= right
        if operator == "$lt":
            return left < right
        return left <= right
    raise ValueError(f"Unsupported operator: {operator}")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


#: Declared Flux field types (``x-type``) a mirror may have, and the JSON values
#: each accepts.
MIRROR_TYPES = ("string", "text", "number", "integer", "boolean")


def fits_type(value: Any, declared: str | None) -> bool:
    """Whether a scalar ``value`` can be written to, or compared with, a field of the
    declared type (``None``: type not known, any string, number or boolean)."""
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if declared is None:
        return isinstance(value, (str, bool, int, float))
    if declared in ("string", "text"):
        return isinstance(value, str)
    if declared == "boolean":
        return isinstance(value, bool)
    if declared == "number":
        return _is_number(value)
    if declared == "integer":
        return _is_number(value) and float(value).is_integer() and abs(value) <= MAX_SAFE_INTEGER
    return False


def mirror_value(field: str, value: Any, declared: str | None) -> Any:
    """The value to write to mirror ``field``; raise for one that does not fit."""
    if not fits_type(value, declared):
        kind = declared or "string, number or boolean"
        raise InvalidValueError(
            f"value['{field}'] is {json.dumps(value, default=str)}, but '{field}' is in "
            f"filter_fields and its field is {kind}; store a {kind} there or remove "
            "the key from filter_fields"
        )
    if declared == "integer":
        return int(value)
    return value


def pushdown_conditions(
    filter: Mapping[str, Any] | None, mirror_types: Mapping[str, str | None]
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Flux ``where`` conditions that narrow the candidates of ``filter``.

    Only conditions whose Flux meaning equals the client check are sent: equality to
    a string, bool or number, and numeric range operators, on a mirrored key whose
    declared type fits the operand. The client check stays the authority.

    Returns ``(conditions, unmirrored, unsupported)``: the keys whose conditions
    could be sent if the key were in ``filter_fields``, and the keys whose
    conditions Flux cannot evaluate at all. Both empty: Flux alone selects exactly
    the matching records.
    """
    if not filter:
        return [], [], []
    out: list[dict[str, Any]] = []
    unmirrored: list[str] = []
    unsupported: list[str] = []
    for field, cond in filter.items():
        declared = mirror_types.get(field)
        conds = _field_conditions(field, cond, declared)
        if conds is None:
            unsupported.append(field)
        elif field not in mirror_types:
            unmirrored.append(field)
        else:
            out.extend(conds)
    return out, unmirrored, unsupported


def _field_conditions(field: str, cond: Any, declared: str | None) -> list[dict[str, Any]] | None:
    if isinstance(cond, Mapping):
        if not any(isinstance(k, str) and k.startswith("$") for k in cond):
            return None
        conds: list[dict[str, Any]] = []
        for op, op_value in cond.items():
            if op == "$eq" and _scalar(op_value) and fits_type(op_value, declared):
                conds.append({f"{field}__eq": op_value})
            elif (
                op in _PUSHDOWN_RANGE
                and _is_number(op_value)
                and math.isfinite(op_value)
                and declared in (None, "number", "integer")
            ):
                conds.append({f"{field}__{_PUSHDOWN_RANGE[op]}": op_value})
            else:
                return None
        return conds
    if _scalar(cond) and fits_type(cond, declared):
        return [{f"{field}__eq": cond}]
    return None


def _scalar(value: Any) -> bool:
    return isinstance(value, (str, bool, int, float))


# --- text ---------------------------------------------------------------------------


def extract_text(value: Mapping[str, Any], paths: Sequence[str], get_text_at_path: Any) -> str:
    """The text to store for search: each path's text, joined with newlines."""
    texts: list[str] = []
    for path in paths:
        if path == "$":
            texts.append(json.dumps(value, ensure_ascii=False, allow_nan=False))
        else:
            texts.extend(t for t in get_text_at_path(value, path) if t)
    return "\n".join(texts)


# --- namespaces ---------------------------------------------------------------------


def literal_prefix(path: Sequence[str]) -> tuple[str, ...]:
    """The labels of a match path before its first wildcard."""
    out: list[str] = []
    for label in path:
        if label == "*":
            break
        out.append(label)
    return tuple(out)


def namespace_matches(namespace: tuple[str, ...], match_type: str, path: Sequence[str]) -> bool:
    """``InMemoryStore``'s ``_does_match`` for one condition."""
    path = tuple(path)
    if len(namespace) < len(path):
        return False
    if match_type == "prefix":
        pairs = zip(namespace, path, strict=False)
    elif match_type == "suffix":
        pairs = zip(reversed(namespace), reversed(path), strict=False)
    else:
        raise ValueError(f"Unsupported match type: {match_type}")
    return all(p == "*" or n == p for n, p in pairs)


def select_namespaces(
    namespaces: Iterable[tuple[str, ...]],
    conditions: Sequence[tuple[str, Sequence[str]]],
    max_depth: int | None,
    limit: int,
    offset: int,
) -> list[tuple[str, ...]]:
    """Filter, truncate, deduplicate, sort and slice, as ``InMemoryStore`` does."""
    selected = [ns for ns in namespaces if all(namespace_matches(ns, t, p) for t, p in conditions)]
    if max_depth is not None:
        selected = sorted({ns[:max_depth] for ns in selected})
    else:
        selected = sorted(set(selected))
    return selected[offset : offset + limit]


# --- cursors ------------------------------------------------------------------------


class MalformedCursorError(ValueError):
    """A list response whose ``next`` is present but carries no usable cursor."""


def next_token(response: Mapping[str, Any]) -> str | None:
    """The ``next`` cursor token of a list response, or ``None`` on the last page.

    Only the token is used; the request is rebuilt by the store, so a ``next`` URL can
    never send the store's credentials elsewhere. A ``next`` that is present but holds
    no token raises :class:`MalformedCursorError`: treating it as the last page would
    return partial results without saying so.
    """
    url = response.get("next")
    if url is None:
        return None
    if not isinstance(url, str) or not url:
        raise MalformedCursorError(f"the response's next cursor is not a URL: {url!r}")
    try:
        values = parse_qs(urlsplit(url).query).get("next")
    except ValueError as exc:
        raise MalformedCursorError(f"the response's next cursor is not a URL: {url!r}") from exc
    if not values or not values[0]:
        raise MalformedCursorError(f"the response's next URL holds no cursor: {url!r}")
    return values[0]


# --- schema -------------------------------------------------------------------------


def declared_type(prop: Any) -> str | None:
    """A ``_schema`` property's field type: its ``x-type`` (``"string"``,
    ``"json"``, ``"integer"``, ``"text[]"`` ...), or ``None`` when absent."""
    if not isinstance(prop, Mapping):
        return None
    x_type = prop.get("x-type")
    return x_type if isinstance(x_type, str) else None


def mirror_types(schema: Any, filter_fields: Sequence[str]) -> dict[str, str | None]:
    """The declared type of each mirror field, from a ``_schema`` answer."""
    properties: Any = {}
    if isinstance(schema, Mapping) and isinstance(schema.get("json_schema"), Mapping):
        properties = schema["json_schema"].get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    out: dict[str, str | None] = {}
    for field in filter_fields:
        declared = declared_type(properties.get(field))
        out[field] = declared if declared in MIRROR_TYPES else None
    return out


def schema_problems(
    schema: Any,
    *,
    namespace_field: str,
    key_field: str,
    value_field: str,
    text_field: str | None,
    search_fields: Sequence[str] | None,
    filter_fields: Sequence[str],
) -> list[str]:
    """What keeps a collection's ``_schema`` answer from serving the store."""
    if not isinstance(schema, Mapping):
        return ["the _schema response is not an object"]
    json_schema = schema.get("json_schema")
    json_schema = json_schema if isinstance(json_schema, Mapping) else {}
    properties = json_schema.get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    required = set(json_schema.get("required") or [])
    filterable = set(schema.get("filterable_fields") or [])
    searchable = set(schema.get("searchable_fields") or [])
    actions = set(schema.get("actions") or [])

    problems: list[str] = []
    for action in ("get_one", "get_many", "create", "update"):
        if action not in actions:
            problems.append(f"the Flux API does not allow {action} on the collection")
    for field in (namespace_field, key_field):
        if field not in properties:
            problems.append(f"'{field}' is not a field of the collection (a string field)")
        elif field not in filterable:
            problems.append(f"'{field}' is not a filterable (searchable string) field")
    if value_field not in properties:
        problems.append(f"'{value_field}' is not a field of the collection (a json field)")
    query_fields = list(search_fields) if search_fields is not None else []
    if text_field is not None:
        if text_field not in properties:
            problems.append(f"'{text_field}' is not a field of the collection (a text field)")
        if search_fields is None:
            query_fields = [text_field]
    for field in query_fields:
        if field == text_field and field not in properties:
            continue  # reported above
        if field in properties and declared_type(properties[field]) not in ("string", "text"):
            problems.append(f"search field '{field}' must be a string or text field")
        if field in properties and field not in searchable:
            problems.append(f"'{field}' is not searchable")
        elif field not in properties:
            problems.append(f"search field '{field}' is not a field of the collection")
    for field in filter_fields:
        if field not in properties:
            problems.append(f"filter field '{field}' is not a field of the collection")
        elif field not in filterable:
            problems.append(f"filter field '{field}' is not filterable")
    expected: list[tuple[str, tuple[str, ...], str]] = [
        (namespace_field, ("string", "text"), "a string field"),
        (key_field, ("string", "text"), "a string field"),
        (value_field, ("json",), "a json field"),
    ]
    if text_field is not None:
        expected.append((text_field, ("string", "text"), "a string or text field"))
    expected.extend(
        (field, MIRROR_TYPES, "a string, text, number, integer or boolean field")
        for field in filter_fields
    )
    for field, allowed, wanted in expected:
        prop = properties.get(field)
        if prop is None:
            continue  # a missing field is reported above
        declared = declared_type(prop)
        if declared not in allowed:
            problems.append(f"'{field}' must be {wanted}, not {declared or 'untyped'}")
        if isinstance(prop, Mapping) and prop.get("x-localizable"):
            problems.append(f"'{field}' must not be localizable")
    optional = [value_field, *([text_field] if text_field else []), *filter_fields]
    for field in optional:
        if field in required:
            problems.append(
                f"'{field}' is required; it must be optional because delete writes only "
                f"'{namespace_field}' and '{key_field}'"
            )
    return problems
