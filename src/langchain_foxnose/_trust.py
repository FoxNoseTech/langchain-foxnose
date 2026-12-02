"""Trust metadata of FoxNose records, as Document metadata.

A record carries trust metadata in ``_sys.trust`` when its collection's guardrails mode
is ``provenance`` or ``screened`` and the Flux API's ``trust_delivery`` is
``metadata``; a files record carries it in ``data.trust``. Trust metadata that is
present but malformed, or of a version or source this package does not know, makes
the whole record untrusted. A record without trust metadata says nothing about trust.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

RECORD_TRUST_SOURCE = "record_write"
FILE_TRUST_SOURCE = "end_user_upload"

# A top-level JSON Pointer (RFC 6901): "/" then a token where "~" is only "~0" or "~1".
_TOP_LEVEL_POINTER = re.compile(r"/(?:[^/~]|~[01])*")


class _Malformed(Exception):
    pass


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _optional(value: Any, check: Any) -> bool:
    return value is None or check(value)


def _absent_or(block: Mapping[str, Any], key: str, check: Callable[[Any], bool]) -> bool:
    """A field that may be absent, but is never ``None`` when present."""
    return key not in block or check(block[key])


def _pointer_field(pointer: Any) -> str:
    if not isinstance(pointer, str) or not _TOP_LEVEL_POINTER.fullmatch(pointer):
        raise _Malformed
    return pointer[1:].replace("~1", "/").replace("~0", "~")


def _dotted_field(path: Any) -> str:
    if (
        not isinstance(path, str)
        or not path
        or path.startswith("/")
        or any(not part for part in path.split("."))
    ):
        raise _Malformed
    return path.split(".", 1)[0]


def _is_str_map(value: Any) -> bool:
    return isinstance(value, Mapping) and all(isinstance(v, str) for v in value.values())


def _record_trust_fields(trust: Any) -> tuple[list[str], bool]:
    """Tainted fields of a ``_sys.trust`` object, and whether it is recognized.

    ``provenance``, ``screened``, ``writers`` and ``sources`` are always present in
    the object FoxNose sends; one that is missing makes it malformed.
    """
    if not isinstance(trust, Mapping):
        raise _Malformed
    ok = (
        _is_int(trust.get("version"))
        and isinstance(trust.get("source"), str)
        and isinstance(trust.get("provenance"), str)
        and isinstance(trust.get("screened"), bool)
        and _optional(trust.get("verdict"), lambda v: isinstance(v, str))
        and _optional(trust.get("reasons"), _is_str_list)
        and _optional(trust.get("path_format"), lambda v: isinstance(v, str))
        and _is_str_list(trust.get("tainted_paths"))
        and _is_str_map(trust.get("writers"))
        and _is_str_map(trust.get("sources"))
    )
    if not ok:
        raise _Malformed
    for path in [*trust["writers"], *trust["sources"]]:
        _pointer_field(path)
    fields = [_pointer_field(p) for p in trust["tainted_paths"]]
    recognized = (
        trust["version"] == 1
        and trust["source"] == RECORD_TRUST_SOURCE
        and trust.get("path_format") == "json_pointer"
    )
    return fields, recognized


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_box(value: Any) -> bool:
    return isinstance(value, list) and all(map(_is_number, value))


def _region_ok(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and _is_int(value.get("page"))
        and isinstance(value.get("reason"), str)
        and _absent_or(value, "boxes", lambda b: isinstance(b, list) and all(map(_is_box, b)))
    )


def _flag_ok(value: Any) -> bool:
    return (
        _region_ok(value)
        and _optional(value.get("scope"), lambda v: isinstance(v, str))
        and _absent_or(
            value, "lines", lambda lines: isinstance(lines, list) and all(map(_is_int, lines))
        )
    )


def _file_trust_fields(trust: Any) -> tuple[list[str], bool]:
    """Tainted fields of a files record's ``data.trust``, and whether it is recognized.

    ``upload``, ``reasons``, ``redacted`` and ``unreliable`` are always present in the
    object FoxNose sends; one that is missing makes it malformed.
    """
    if not isinstance(trust, Mapping):
        raise _Malformed
    ok = (
        _is_int(trust.get("version"))
        and isinstance(trust.get("source"), str)
        and "upload" in trust
        and _optional(trust["upload"], lambda v: isinstance(v, str))
        and isinstance(trust.get("verdict"), str)
        and isinstance(trust.get("processing"), str)
        and _is_str_list(trust.get("reasons"))
        and isinstance(trust.get("redacted"), list)
        and all(map(_region_ok, trust["redacted"]))
        and isinstance(trust.get("unreliable"), list)
        and all(map(_flag_ok, trust["unreliable"]))
        and _is_str_list(trust.get("tainted_paths"))
    )
    if not ok:
        raise _Malformed
    fields = [_dotted_field(p) for p in trust["tainted_paths"]]
    return fields, trust["version"] == 1 and trust["source"] == FILE_TRUST_SOURCE


def _is_file_block(value: Any) -> bool:
    return isinstance(value, Mapping) and "uuid" in value and "processing" in value


def is_files_record(result: Mapping[str, Any]) -> bool:
    """Whether a Flux result is a record of a files collection.

    The file block's key is the collection's own (``file`` by default), so a files
    record is known by the block's shape (an object with ``uuid`` and
    ``processing``) or by a ``data.trust`` with source ``end_user_upload``.
    """
    data = result.get("data")
    if not isinstance(data, Mapping):
        return False
    trust = data.get("trust")
    if isinstance(trust, Mapping) and trust.get("source") == FILE_TRUST_SOURCE:
        return True
    return any(_is_file_block(value) for value in data.values())


def file_block(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """The file block of a files record's ``data``, or ``{}`` when it has none.

    The block whose ``uuid`` is the trust object's ``upload`` wins; then ``file``;
    then the first object with ``uuid`` and ``processing``.
    """
    blocks = {key: value for key, value in data.items() if _is_file_block(value)}
    trust = data.get("trust")
    upload = trust.get("upload") if isinstance(trust, Mapping) else None
    for value in blocks.values():
        if upload is not None and value.get("uuid") == upload:
            return value
    if "file" in blocks:
        return blocks["file"]
    return next(iter(blocks.values()), {})


def trust_metadata(
    result: Mapping[str, Any],
    *,
    content_fields: Iterable[str] | None,
    require: bool = False,
) -> dict[str, Any] | None:
    """The ``trust``, ``untrusted`` and ``untrusted_fields`` metadata of one result.

    Args:
        result: A Flux record (``{"_sys": ..., "data": ...}``).
        content_fields: The ``data`` fields ``page_content`` is built from, or ``None``
            when a custom mapper builds it (then any tainted field taints it).
        require: Treat a record without trust metadata as untrusted.

    Returns:
        ``None`` when the record carries no trust metadata and ``require`` is off.
    """
    sys_block = result.get("_sys")
    data = result.get("data")
    all_fields = sorted(data) if isinstance(data, Mapping) else []
    record_trust_present = isinstance(sys_block, Mapping) and "trust" in sys_block
    files = is_files_record(result)

    if not record_trust_present and not files:
        if not require:
            return None
        return {"trust": None, "untrusted": True, "untrusted_fields": all_fields}

    raw_trust: Any = None
    tainted: set[str] = set()
    whole_record = False
    if record_trust_present:
        raw_trust = sys_block["trust"]  # type: ignore[index]
        try:
            fields, recognized = _record_trust_fields(raw_trust)
            tainted.update(fields)
            whole_record = whole_record or not recognized
        except _Malformed:
            whole_record = True
    if files:
        file_trust = data.get("trust")  # type: ignore[union-attr]
        if not record_trust_present:
            raw_trust = file_trust
        try:
            fields, recognized = _file_trust_fields(file_trust)
            tainted.update(fields)
            whole_record = whole_record or not recognized
        except _Malformed:
            whole_record = True

    if whole_record:
        everything = sorted(set(all_fields) | tainted)
        return {"trust": raw_trust, "untrusted": True, "untrusted_fields": everything}
    if files:
        untrusted = True
    elif content_fields is None:
        untrusted = bool(tainted)
    else:
        untrusted = bool(tainted.intersection(content_fields))
    return {"trust": raw_trust, "untrusted": untrusted, "untrusted_fields": sorted(tainted)}
