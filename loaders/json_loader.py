import json
import os
from collections.abc import Iterator, Mapping
from io import StringIO
from pathlib import Path
from typing import Any, TextIO

import ijson
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

_MISSING = object()
_INLINE_SOURCE = "<json_string>"
_RESERVED_METADATA_FIELDS = {"source", "row"}


class _UTF8TranscodingReader:
    """Present a text stream to ijson as UTF-8 bytes without buffering it."""

    def __init__(self, text_stream: TextIO):
        self._text_stream = text_stream
        self._buffer = bytearray()

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            remaining_text = self._text_stream.read().encode("utf-8")
            result = bytes(self._buffer) + remaining_text
            self._buffer.clear()
            return result

        while len(self._buffer) < size:
            text = self._text_stream.read(max(1, size - len(self._buffer)))
            if not text:
                break
            self._buffer.extend(text.encode("utf-8"))

        result = bytes(self._buffer[:size])
        del self._buffer[:size]
        return result

    def seek(self, offset: int, whence: int = 0) -> int:
        self._buffer.clear()
        return self._text_stream.seek(offset, whence)


class JsonLoader(BaseLoader):
    """Load JSON strings, files, or all JSON files in a directory.

    Directory traversal is recursive, case-insensitive for the ``.json``
    extension, and sorted by path. Empty directories yield no documents.
    A JSON array produces one document per item; an object or scalar produces
    one document. ``records_path`` can select an array of records using
    dot-separated object keys and numeric list indexes (for example,
    ``"data.records"`` or ``"$.data.records"``). The metadata field names
    ``source`` and ``row`` are reserved for loader-generated values. Array
    records are parsed incrementally; a ``records_path`` containing a numeric
    list index uses the standard parser because ijson prefixes do not expose
    array indexes.
    """

    def __init__(
        self,
        file_path: str | Path | None = None,
        *,
        json_string: str | None = None,
        encoding: str = "utf-8-sig",
        content_fields: list[str] | None = None,
        metadata_fields: list[str] | None = None,
        records_path: str | None = None,
    ):
        """Initialize the loader with either a path or JSON text.

        ``file_path`` is always treated as a filesystem path. JSON text must be
        passed explicitly with ``json_string``.
        """
        if file_path is not None and json_string is not None:
            raise ValueError("Pass either file_path or json_string, not both.")
        if file_path is None and json_string is None:
            raise ValueError("Either file_path or json_string must be provided.")
        reserved_fields = _RESERVED_METADATA_FIELDS & set(metadata_fields or [])
        if reserved_fields:
            raise ValueError(
                f"metadata_fields cannot include reserved fields: "
                f"{sorted(reserved_fields)}"
            )

        self.encoding = encoding
        self.content_fields = content_fields
        self.metadata_fields = metadata_fields
        self.records_path = records_path
        self.json_string = json_string
        self.file_path: Path | None = None

        if file_path is not None:
            self.file_path = Path(file_path)

    def lazy_load(self) -> Iterator[Document]:
        """Lazily yield documents from the configured input."""
        if self.json_string is not None:
            stream = _UTF8TranscodingReader(StringIO(self.json_string))
            yield from self._documents_from_records(
                self._iter_records(stream, _INLINE_SOURCE),
                _INLINE_SOURCE,
            )
            return

        file_path = self.file_path
        if file_path is None:
            raise ValueError("Either file_path or json_string must be provided.")

        try:
            is_directory = file_path.is_dir()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"JSON path not found: {file_path}"
            ) from error
        except PermissionError as error:
            raise PermissionError(
                f"Permission denied while accessing: {file_path}"
            ) from error

        if is_directory:
            for json_file in self._iter_json_files(file_path):
                yield from self._lazy_load_file(json_file)
            return

        yield from self._lazy_load_file(file_path)

    def _iter_json_files(self, directory: Path) -> Iterator[Path]:
        """Recursively yield JSON files in deterministic order."""
        try:
            with os.scandir(directory) as scanner:
                entries = sorted(
                    scanner,
                    key=lambda entry: (entry.name.casefold(), entry.name),
                )
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"JSON directory not found: {directory}"
            ) from error
        except PermissionError as error:
            raise PermissionError(
                f"Permission denied while traversing JSON directory: {directory}"
            ) from error

        for entry in entries:
            entry_path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    yield from self._iter_json_files(entry_path)
                elif (
                    entry.is_file(follow_symlinks=False)
                    and entry_path.suffix.casefold() == ".json"
                ):
                    yield entry_path
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"JSON path disappeared during directory traversal: {entry_path}"
                ) from error
            except PermissionError as error:
                raise PermissionError(
                    f"Permission denied while traversing: {entry_path}"
                ) from error

    def _lazy_load_file(self, file_path: Path) -> Iterator[Document]:
        """Lazily yield documents from one JSON file."""
        try:
            with file_path.open("r", encoding=self.encoding) as file:
                stream = _UTF8TranscodingReader(file)
                yield from self._documents_from_records(
                    self._iter_records(stream, str(file_path)),
                    str(file_path),
                )
        except FileNotFoundError as error:
            raise FileNotFoundError(f"JSON file not found: {file_path}") from error
        except PermissionError as error:
            raise PermissionError(
                f"Permission denied while reading JSON file: {file_path}"
            ) from error

    def _iter_records(
        self,
        stream: _UTF8TranscodingReader,
        source: str,
    ) -> Iterator[Any]:
        """Incrementally parse records from a JSON stream."""
        try:
            if self.records_path is None:
                stream.seek(0)
                first_character = b""
                while character := stream.read(1):
                    if not character.isspace():
                        first_character = character
                        break
                stream.seek(0)
                prefix = "item" if first_character == b"[" else ""
                yield from ijson.items(stream, prefix, use_float=True)
                return

            path_parts = self._records_path_parts()
            if any(part.isdecimal() for part in path_parts):
                # ijson prefixes do not expose array indexes, so preserve support
                # for indexed records_path values with the standard parser.
                stream.seek(0)
                yield from self._records_from_data(json.load(stream))
                return

            target_prefix = ".".join(path_parts)
            stream.seek(0)
            target_is_array = False
            target_exists = False
            for prefix, event, _ in ijson.parse(stream, use_float=True):
                if prefix == target_prefix:
                    target_exists = True
                    target_is_array = event == "start_array"
                    break

            if not target_exists:
                raise ValueError(f"records_path not found: {self.records_path}")
            if not target_is_array:
                raise ValueError(
                    "records_path must point to a JSON array: "
                    f"{self.records_path}"
                )

            stream.seek(0)
            item_prefix = f"{target_prefix}.item" if target_prefix else "item"
            yield from ijson.items(stream, item_prefix, use_float=True)
        except ijson.JSONError as error:
            raise ValueError(f"Invalid JSON in {source}: {error}") from error

    def _records_path_parts(self) -> list[str]:
        """Normalize a records path to its dot-separated components."""
        if self.records_path is None:
            return []
        path = self.records_path.removeprefix("$.")
        if path == "$":
            return []
        return path.split(".") if path else []

    def _records_from_data(self, data: Any) -> list[Any]:
        """Resolve records with the standard parser for indexed paths."""
        if self.records_path is not None:
            records = self._get_path(data, self.records_path)
            if records is _MISSING:
                raise ValueError(f"records_path not found: {self.records_path}")
            if not isinstance(records, list):
                raise ValueError(
                    f"records_path must point to a JSON array: {self.records_path}"
                )
            return records

        if isinstance(data, list):
            return data
        return [data]

    def _documents_from_records(
        self,
        records: Iterator[Any],
        source: str,
    ) -> Iterator[Document]:
        for row_number, record in enumerate(records, start=1):
            if self.content_fields is None:
                content = record
            else:
                self._require_object(record, "content_fields")
                content = {
                    field: value
                    for field in self.content_fields
                    if (value := self._get_path(record, field)) is not _MISSING
                }

            if self.metadata_fields is None:
                metadata: dict[str, Any] = {}
            else:
                self._require_object(record, "metadata_fields")
                metadata = {
                    field: value
                    for field in self.metadata_fields
                    if (value := self._get_path(record, field)) is not _MISSING
                }

            metadata["source"] = source
            metadata["row"] = row_number

            yield Document(
                page_content=json.dumps(content, ensure_ascii=False),
                metadata=metadata,
            )

    @staticmethod
    def _get_path(value: Any, path: str) -> Any:
        """Resolve a dot-separated path through JSON objects and arrays."""
        normalized_path = path.removeprefix("$.")
        if normalized_path == "$":
            normalized_path = ""
        if not normalized_path:
            return value

        current = value
        for part in normalized_path.split("."):
            if isinstance(current, Mapping) and part in current:
                current = current[part]
            elif isinstance(current, list) and part.isdecimal():
                index = int(part)
                if index >= len(current):
                    return _MISSING
                current = current[index]
            else:
                return _MISSING
        return current

    @staticmethod
    def _require_object(record: Any, fields_name: str) -> None:
        if not isinstance(record, Mapping):
            raise TypeError(f"{fields_name} can only be used with JSON objects.")
