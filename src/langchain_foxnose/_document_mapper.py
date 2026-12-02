"""Pure function to map FoxNose search results to LangChain Document objects."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.documents import Document

from langchain_foxnose._trust import is_files_record, trust_metadata


def map_results_to_documents(
    results: list[dict[str, Any]],
    *,
    page_content_field: str | None = None,
    page_content_fields: list[str] | None = None,
    page_content_separator: str = "\n\n",
    page_content_mapper: Callable[[dict[str, Any]], str] | None = None,
    metadata_fields: list[str] | None = None,
    exclude_metadata_fields: list[str] | None = None,
    include_sys_metadata: bool = True,
    include_trust_metadata: bool = True,
    require_trust_metadata: bool = False,
) -> list[Document]:
    """Convert FoxNose search results into LangChain Documents.

    This is a pure function with no side effects.

    Each result is expected to have the FoxNose shape::

        {"_sys": {"key": "...", ...}, "data": {"title": "...", "body": "...", ...}}

    Args:
        results: List of result dicts from the FoxNose ``_search`` response.
        page_content_field: Single ``data`` field to use as ``page_content``.
        page_content_fields: Multiple ``data`` fields concatenated with *separator*.
        page_content_separator: Separator when using *page_content_fields*.
        page_content_mapper: Custom callable ``(result) -> str`` for full control.
        metadata_fields: Whitelist of ``data`` fields to include in metadata.
        exclude_metadata_fields: Blacklist of ``data`` fields to exclude from metadata.
        include_sys_metadata: Whether to include ``_sys`` fields in metadata.
        include_trust_metadata: Whether to add ``trust``, ``untrusted`` and
            ``untrusted_fields`` to the metadata of a record that carries trust
            metadata. Independent of ``include_sys_metadata``.
        require_trust_metadata: Treat a record without trust metadata as untrusted.
            Use it when the collection's guardrails or the Flux API's
            ``trust_delivery`` may be off.

    Returns:
        A list of :class:`langchain_core.documents.Document` objects.

    Raises:
        ValueError: ``require_trust_metadata`` is on and ``include_trust_metadata``
            is off.
    """
    if require_trust_metadata and not include_trust_metadata:
        raise ValueError("require_trust_metadata=True needs include_trust_metadata=True")
    documents: list[Document] = []

    for result in results:
        page_content = _extract_page_content(
            result,
            page_content_field=page_content_field,
            page_content_fields=page_content_fields,
            page_content_separator=page_content_separator,
            page_content_mapper=page_content_mapper,
        )
        metadata = _extract_metadata(
            result,
            page_content_field=page_content_field,
            page_content_fields=page_content_fields,
            page_content_mapper=page_content_mapper,
            metadata_fields=metadata_fields,
            exclude_metadata_fields=exclude_metadata_fields,
            include_sys_metadata=include_sys_metadata,
        )
        if include_trust_metadata:
            trust = trust_metadata(
                result,
                content_fields=None
                if page_content_mapper is not None
                else _get_content_fields(
                    page_content_field=page_content_field,
                    page_content_fields=page_content_fields,
                    page_content_mapper=None,
                ),
                require=require_trust_metadata,
            )
            if trust is not None:
                metadata.update(trust)
        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents


def _extract_page_content(
    result: dict[str, Any],
    *,
    page_content_field: str | None,
    page_content_fields: list[str] | None,
    page_content_separator: str,
    page_content_mapper: Callable[[dict[str, Any]], str] | None,
) -> str:
    """Extract page_content from a single result."""
    if page_content_mapper is not None:
        return page_content_mapper(result)

    data = result.get("data") or {}
    # Only a files record's ``content`` is a list of pages to join.
    pages_field = "content" if is_files_record(result) else None

    if page_content_field is not None:
        value = data.get(page_content_field, "")
        return _as_text(value, page_content_separator, page_content_field == pages_field)

    if page_content_fields is not None:
        parts: list[str] = []
        for field in page_content_fields:
            value = data.get(field)
            if value is not None:
                parts.append(_as_text(value, page_content_separator, field == pages_field))
        return page_content_separator.join(parts)

    return ""


def _extract_metadata(
    result: dict[str, Any],
    *,
    page_content_field: str | None,
    page_content_fields: list[str] | None,
    page_content_mapper: Callable[[dict[str, Any]], str] | None,
    metadata_fields: list[str] | None,
    exclude_metadata_fields: list[str] | None,
    include_sys_metadata: bool,
) -> dict[str, Any]:
    """Extract metadata from a single result."""
    metadata: dict[str, Any] = {}

    # System metadata
    if include_sys_metadata:
        sys_data = result.get("_sys", {})
        for key in ("key", "folder", "created_at", "updated_at"):
            if key in sys_data:
                metadata[key] = sys_data[key]

    # Data fields for metadata
    data = result.get("data") or {}
    content_fields = _get_content_fields(
        page_content_field=page_content_field,
        page_content_fields=page_content_fields,
        page_content_mapper=page_content_mapper,
    )

    if metadata_fields is not None:
        # Whitelist mode: only include specified fields
        for field in metadata_fields:
            if field in data:
                metadata[field] = data[field]
    else:
        # Include all data fields except content fields and excluded fields
        exclude_set = set(exclude_metadata_fields or [])
        for field, value in data.items():
            if field in content_fields:
                continue
            if field in exclude_set:
                continue
            metadata[field] = value

    return metadata


def _get_content_fields(
    *,
    page_content_field: str | None,
    page_content_fields: list[str] | None,
    page_content_mapper: Callable[[dict[str, Any]], str] | None,
) -> Sequence[str]:
    """Return the set of field names used for page_content (to exclude from metadata)."""
    if page_content_mapper is not None:
        # With a custom mapper, we don't know which fields are used
        return ()
    if page_content_field is not None:
        return (page_content_field,)
    if page_content_fields is not None:
        return page_content_fields
    return ()


def file_pages(value: Any) -> list[tuple[int, str]] | None:
    """The pages of a files record's ``content``: ``(page, text)`` sorted by page.

    Entries that are not an object with an integer ``page`` and a string ``text`` are
    left out, and the valid ones kept; repeated page numbers keep their order. ``None``
    when ``value`` is not a list or holds no valid page.
    """
    if not isinstance(value, list):
        return None
    pages = [
        (item["page"], item["text"])
        for item in value
        if isinstance(item, dict)
        and type(item.get("page")) is int
        and isinstance(item.get("text"), str)
    ]
    return sorted(pages, key=lambda pair: pair[0]) if pages else None


def _as_text(value: Any, separator: str, pages_field: bool = False) -> str:
    """A field value as text. A files record's ``content`` joins its page texts; a
    list without a valid page is no text at all, never the list's ``str()``."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if pages_field and isinstance(value, list):
        return separator.join(text for _, text in file_pages(value) or [])
    return str(value)
