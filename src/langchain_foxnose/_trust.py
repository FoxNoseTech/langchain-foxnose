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
from collections.abc import Iterable, Mapping
from typing import Any

RECORD_TRUST_SOURCE = "record_write"
FILE_TRUST_SOURCE = "end_user_upload"
FILE_VERDICTS = ("clean", "suspicious")
PROVENANCE_STATES = ("recorded", "unknown")
FILE_PROCESSING = ("agent_ready", "storage_only")
FLAG_SCOPES = ("line", "page", "region")
# The key of a collection's file block unless the collection names it otherwise.
DEFAULT_FILE_BLOCK_KEY = "file"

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

    ``provenance``, ``screened``, ``path_format``, ``writers`` and ``sources`` are
    always present in the object FoxNose sends; one that is missing makes it
    malformed.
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
        and isinstance(trust.get("path_format"), str)
        and _is_str_list(trust.get("tainted_paths"))
        and _is_str_map(trust.get("writers"))
        and _is_str_map(trust.get("sources"))
    )
    if not ok:
        raise _Malformed
    # A screened revision carries verdict and reasons together (absent, never null),
    # and ``screened`` only with them; one writer per tainted path, a source only
    # for one.
    if (
        ("verdict" in trust and trust["verdict"] is None)
        or ("reasons" in trust and trust["reasons"] is None)
        or ("verdict" in trust) != ("reasons" in trust)
        or (trust["screened"] and "verdict" not in trust)
        or set(trust["writers"]) != set(trust["tainted_paths"])
        or not set(trust["sources"]) <= set(trust["tainted_paths"])
        # writers not recorded: no path is known to be tainted (nor, so, a writer
        # or source)
        or (trust["provenance"] == "unknown" and trust["tainted_paths"])
    ):
        raise _Malformed
    for path in [*trust["writers"], *trust["sources"]]:
        _pointer_field(path)
    fields = [_pointer_field(p) for p in trust["tainted_paths"]]
    recognized = (
        trust["version"] == 1
        and trust["source"] == RECORD_TRUST_SOURCE
        and trust["provenance"] in PROVENANCE_STATES
        and trust["path_format"] == "json_pointer"
        and trust.get("verdict") in (None, *FILE_VERDICTS)
    )
    return fields, recognized


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_box(value: Any) -> bool:
    # [x0, y0, x1, y1], each a fraction of the page, with x0 <= x1 and y0 <= y1
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(_is_number(v) and 0 <= v <= 1 for v in value)
        and value[0] <= value[2]
        and value[1] <= value[3]
    )


def _region_ok(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and _is_int(value.get("page"))
        and value["page"] >= 1
        and isinstance(value.get("reason"), str)
        and isinstance(value.get("boxes"), list)
        and all(map(_is_box, value["boxes"]))
    )


def _flag_ok(value: Any) -> bool:
    return (
        _region_ok(value)
        and "scope" in value
        and _optional(value["scope"], lambda v: v in FLAG_SCOPES)
        and isinstance(value.get("lines"), list)
        and all(_is_int(line) and line >= 0 for line in value["lines"])
    )


def _file_trust_fields(trust: Any) -> tuple[list[str], bool]:
    """Tainted fields of a files record's ``data.trust``, and whether it is recognized.

    Every field is always present in the object FoxNose sends (a region's ``boxes``;
    a flag's ``scope`` and ``lines`` too); one that is missing makes it malformed.
    """
    if not isinstance(trust, Mapping):
        raise _Malformed
    ok = (
        _is_int(trust.get("version"))
        and isinstance(trust.get("source"), str)
        and isinstance(trust.get("upload"), str)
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
    recognized = (
        trust["version"] == 1
        and trust["source"] == FILE_TRUST_SOURCE
        and trust["verdict"] in FILE_VERDICTS
        and trust["processing"] in FILE_PROCESSING
    )
    return fields, recognized


def _is_file_block(key: str, value: Any) -> bool:
    # A file block on its own: ``file`` (the default key) with ``processing``, which a
    # storage-only block also has (a missing ``uuid`` then leaves ``upload`` unbound:
    # malformed, not skipped), or one under any key with the ``uuid`` and
    # ``tainted_paths`` an agent-ready block adds. A customer component elsewhere with
    # only ``uuid`` and ``processing`` is not a file block.
    return (
        isinstance(value, Mapping)
        and "processing" in value
        and (key == DEFAULT_FILE_BLOCK_KEY or ("uuid" in value and "tainted_paths" in value))
    )


def _file_blocks(data: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {key: value for key, value in data.items() if _is_file_block(key, value)}


def _bound_block(data: Mapping[str, Any]) -> Mapping[str, Any] | None:
    # The object of ``data`` with ``processing`` whose string ``uuid`` is
    # ``data.trust.upload``: the block the trust object names, under any key (a
    # storage-only block under the collection's own key has no ``tainted_paths``).
    trust = data.get("trust")
    upload = trust.get("upload") if isinstance(trust, Mapping) else None
    if not isinstance(upload, str) or not upload:
        return None
    for key, value in data.items():
        if (
            key != "trust"
            and isinstance(value, Mapping)
            and "processing" in value
            and value.get("uuid") == upload
        ):
            return value
    return None


def is_files_record(result: Mapping[str, Any]) -> bool:
    """Whether a Flux result is a record of a files collection.

    A files record is known by a ``data.trust`` with source ``end_user_upload``, or
    by its file block: ``file`` with ``processing``, an object under
    another key with ``uuid``, ``processing`` and ``tainted_paths``, or an object with
    ``processing`` whose ``uuid`` is ``data.trust.upload``. A customer field named
    ``trust`` alone does not make one.
    """
    data = result.get("data")
    if not isinstance(data, Mapping):
        return False
    trust = data.get("trust")
    return (
        (isinstance(trust, Mapping) and trust.get("source") == FILE_TRUST_SOURCE)
        or bool(_file_blocks(data))
        or _bound_block(data) is not None
    )


def file_block(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """The file block of a files record's ``data``, or ``{}`` when it has none.

    The block whose ``uuid`` is the trust object's ``upload`` wins; then ``file``;
    then the first other file block.
    """
    bound = _bound_block(data)
    if bound is not None:
        return bound
    blocks = _file_blocks(data)
    if "file" in blocks:
        return blocks["file"]
    return next(iter(blocks.values()), {})


def file_block_candidates(data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every object of ``data`` that may be the file block: each one the trust
    object's ``upload`` names and each file block. A files record has one."""
    trust = data.get("trust")
    upload = trust.get("upload") if isinstance(trust, Mapping) else None
    blocks = _file_blocks(data)
    return [
        value
        for key, value in data.items()
        if key in blocks
        or (
            key != "trust"
            and isinstance(upload, str)
            and upload
            and isinstance(value, Mapping)
            and "processing" in value
            and value.get("uuid") == upload
        )
    ]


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
        # A files record's trust object is ``data.trust``: its verdict, processing,
        # redactions and unreliable regions are the file's.
        file_trust = data.get("trust")  # type: ignore[union-attr]
        raw_trust = file_trust
        try:
            fields, recognized = _file_trust_fields(file_trust)
            # upload names the file block, which a files record always has
            block = _bound_block(data)  # type: ignore[arg-type]
            if block is None:
                raise _Malformed
            # Flux reports agent_ready exactly when the block is agent_ready
            if (block["processing"] == "agent_ready") != (
                file_trust["processing"] == "agent_ready"
            ):
                raise _Malformed
            tainted.update(fields)
            whole_record = whole_record or not recognized
        except _Malformed:
            whole_record = True

    if whole_record:
        # every field of data, and none of the paths an unread object lists
        return {"trust": raw_trust, "untrusted": True, "untrusted_fields": all_fields}
    if files:
        untrusted = True
    elif content_fields is None:
        untrusted = bool(tainted)
    else:
        untrusted = bool(tainted.intersection(content_fields))
    return {"trust": raw_trust, "untrusted": untrusted, "untrusted_fields": sorted(tainted)}
