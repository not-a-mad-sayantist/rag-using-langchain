import logging
from collections.abc import Iterator
from csv import DictReader
from pathlib import Path
from typing import Any, Literal

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class CSVLoader(BaseLoader):
    """Loader that loads documents from one or more CSV files.

    Malformed rows have missing fields (``None``) or extra fields. In ``lenient``
    mode, such rows are logged as warnings and still yielded: missing fields are
    omitted from the document, and extra fields are ignored. Empty strings count
    as present values, and values are not whitespace-trimmed. ``strict`` mode
    raises on malformed rows, while ``skip`` mode logs a warning and drops them.
    When given a directory, the loader recursively processes files with a
    case-insensitive ``.csv`` extension in sorted order. A directory with no CSV
    files yields no documents.
    """

    def __init__(
        self,
        file_path: str | Path,
        content_columns: list[str] | None = None,
        metadata_columns: list[str] | None = None,
        mode: Literal["strict", "lenient", "skip"] = "skip",
        encoding: str = "utf-8-sig",
    ):
        """Initialize the loader.

        Args:
            file_path: CSV file path or directory as a string or ``Path``. A
                directory is searched recursively for CSV files.
            content_columns: CSV columns included in document content.
            metadata_columns: CSV columns included in document metadata.
            mode: How malformed rows are handled. ``lenient`` logs a warning,
                yields the row, omits missing fields, and ignores extra fields.
                Empty strings are retained and whitespace is not trimmed.
            encoding: Text encoding used to read the CSV file.
        """
        if mode not in {"strict", "lenient", "skip"}:
            raise ValueError(f"Unsupported CSV loading mode: {mode}")

        self.file_path = Path(file_path)
        self.content_columns = content_columns
        self.metadata_columns = metadata_columns
        self.mode = mode
        self.encoding = encoding

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load rows from a CSV file or all CSVs in a directory."""
        if self.file_path.is_dir():
            csv_files = sorted(
                path
                for path in self.file_path.rglob("*")
                if path.is_file() and path.suffix.casefold() == ".csv"
            )
            for csv_file in csv_files:
                yield from self._lazy_load_file(csv_file)
            return

        yield from self._lazy_load_file(self.file_path)

    def _lazy_load_file(self, file_path: Path) -> Iterator[Document]:
        """Lazily load rows from a single CSV file."""
        try:
            with file_path.open(
                "r",
                encoding=self.encoding,
                newline="",
            ) as file:
                restkey = "_csv_loader_extra_values"
                reader = DictReader(file, restkey=restkey, restval=None)
                fieldnames = reader.fieldnames or []

                # Validate CSV headers
                if not fieldnames:
                    raise ValueError("CSV file must contain a header row.")

                while restkey in fieldnames:
                    restkey += "_"
                reader.restkey = restkey

                content_columns = self.content_columns
                metadata_columns = self.metadata_columns

                # Determine content and metadata columns
                if content_columns is None:
                    if metadata_columns is None:
                        content_columns = fieldnames
                    else:
                        content_columns = [
                            col for col in fieldnames if col not in metadata_columns
                        ]

                if metadata_columns is None:
                    metadata_columns = [
                        col for col in fieldnames if col not in content_columns
                    ]

                # Validate column configuration
                if set(content_columns) & set(metadata_columns):
                    message = "A column cannot belong to both content and metadata."
                    raise ValueError(message)

                selected_columns = set(content_columns) | set(metadata_columns)

                unknown_columns = selected_columns - set(fieldnames)

                if unknown_columns:
                    message = f"Unknown CSV columns: {sorted(unknown_columns)}"
                    raise ValueError(message)

                # Process CSV rows incrementally
                for row_number, row in enumerate(reader, start=1):
                    missing_columns = [
                        column for column in fieldnames if row.get(column) is None
                    ]
                    extra_values = row.get(restkey)

                    if missing_columns or extra_values is not None:
                        problems = []
                        if missing_columns:
                            problems.append(
                                f"missing values for columns {missing_columns}"
                            )
                        if extra_values is not None:
                            problems.append(f"extra values {extra_values}")
                        detail = "; ".join(problems)

                        if self.mode == "strict":
                            raise ValueError(
                                f"Malformed CSV row {row_number}: {detail}"
                            )

                        if self.mode == "skip":
                            logger.warning(
                                "Skipping malformed CSV row %d in %s: %s",
                                row_number,
                                file_path,
                                detail,
                            )
                            continue

                        logger.warning(
                            "Loading malformed CSV row %d in lenient mode from %s: %s",
                            row_number,
                            file_path,
                            detail,
                        )

                    page_content = "\n".join(
                        f"{column}: {row[column]}"
                        for column in content_columns
                        if row.get(column) is not None
                    )

                    metadata: dict[str, Any] = {
                        column: row[column]
                        for column in metadata_columns
                        if row.get(column) is not None
                    }

                    metadata["source"] = str(file_path)
                    metadata["row"] = row_number

                    yield Document(
                        page_content=page_content,
                        metadata=metadata,
                    )

        except FileNotFoundError as e:
            raise FileNotFoundError(f"CSV file not found: {file_path}") from e

        except PermissionError as e:
            raise PermissionError(
                f"Permission denied while reading: {file_path}"
            ) from e
