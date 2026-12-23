import logging
from pathlib import Path

import pytest

from loaders.csv_loader import CSVLoader


def test_loads_all_columns_by_default(tmp_path: Path) -> None:
    csv_path = tmp_path / "people.csv"
    csv_path.write_text(
        "id,name,role\n1,Alice,Engineer\n2,Bob,Designer\n",
        encoding="utf-8",
    )

    documents = CSVLoader(csv_path).load()

    assert [document.page_content for document in documents] == [
        "id: 1\nname: Alice\nrole: Engineer",
        "id: 2\nname: Bob\nrole: Designer",
    ]
    assert [document.metadata for document in documents] == [
        {"source": str(csv_path), "row": 1},
        {"source": str(csv_path), "row": 2},
    ]


def test_selects_content_and_metadata_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "people.csv"
    csv_path.write_text(
        "id,name,role\n1,Alice,Engineer\n",
        encoding="utf-8",
    )

    document = CSVLoader(
        csv_path,
        content_columns=["name"],
        metadata_columns=["id"],
    ).load()[0]

    assert document.page_content == "name: Alice"
    assert document.metadata == {"id": "1", "source": str(csv_path), "row": 1}


def test_infers_content_columns_when_only_metadata_is_set(tmp_path: Path) -> None:
    csv_path = tmp_path / "people.csv"
    csv_path.write_text(
        "id,name,role\n1,Alice,Engineer\n",
        encoding="utf-8",
    )

    document = CSVLoader(csv_path, metadata_columns=["id"]).load()[0]

    assert document.page_content == "name: Alice\nrole: Engineer"
    assert document.metadata["id"] == "1"


def test_rejects_overlapping_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "people.csv"
    csv_path.write_text("id,name\n1,Alice\n", encoding="utf-8")

    with pytest.raises(ValueError, match="both content and metadata"):
        CSVLoader(
            csv_path,
            content_columns=["id"],
            metadata_columns=["id"],
        ).load()


def test_rejects_unknown_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "people.csv"
    csv_path.write_text("id,name\n1,Alice\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown CSV columns"):
        CSVLoader(csv_path, content_columns=["unknown"]).load()


def test_strict_mode_raises_for_malformed_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "malformed.csv"
    csv_path.write_text(
        "name,role\nAlice,Engineer\nBob\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Malformed CSV row 2"):
        CSVLoader(csv_path, mode="strict").load()


def test_lenient_mode_yields_malformed_rows_and_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_path = tmp_path / "malformed.csv"
    csv_path.write_text(
        "name,role\nAlice,Engineer\nBob\nCara,Designer,extra\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="loaders.csv_loader"):
        documents = CSVLoader(csv_path, mode="lenient").load()

    assert [document.page_content for document in documents] == [
        "name: Alice\nrole: Engineer",
        "name: Bob",
        "name: Cara\nrole: Designer",
    ]
    assert "Loading malformed CSV row 2 in lenient mode" in caplog.text
    assert "Loading malformed CSV row 3 in lenient mode" in caplog.text


def test_skip_mode_drops_malformed_rows_and_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_path = tmp_path / "malformed.csv"
    csv_path.write_text(
        "name,role\nAlice,Engineer\nBob\nCara,Designer,extra\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="loaders.csv_loader"):
        documents = CSVLoader(csv_path, mode="skip").load()

    assert [document.page_content for document in documents] == [
        "name: Alice\nrole: Engineer"
    ]
    assert "Skipping malformed CSV row 2" in caplog.text
    assert "Skipping malformed CSV row 3" in caplog.text


def test_empty_values_and_whitespace_are_preserved(tmp_path: Path) -> None:
    csv_path = tmp_path / "values.csv"
    csv_path.write_text(
        "name,role\nAlice,\nBob, Designer \n",
        encoding="utf-8",
    )

    documents = CSVLoader(csv_path, mode="strict").load()

    assert documents[0].page_content == "name: Alice\nrole: "
    assert documents[1].page_content == "name: Bob\nrole:  Designer "


def test_recursively_loads_csv_files_case_insensitively_in_sorted_order(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "a.csv").write_text("name\nAlice\n", encoding="utf-8")
    (nested / "b.CsV").write_text("name\nBob\n", encoding="utf-8")
    (nested / "ignored.txt").write_text("name\nIgnored\n", encoding="utf-8")

    documents = CSVLoader(tmp_path).load()

    assert [document.page_content for document in documents] == [
        "name: Alice",
        "name: Bob",
    ]
    assert [Path(document.metadata["source"]).name for document in documents] == [
        "a.csv",
        "b.CsV",
    ]


def test_empty_directory_yields_no_documents(tmp_path: Path) -> None:
    assert CSVLoader(tmp_path).load() == []


def test_supports_bom_and_configured_encodings(tmp_path: Path) -> None:
    bom_path = tmp_path / "bom.csv"
    # byte order mark (BOM) is written as UTF-8, but the file is read with UTF-8-SIG to strip it
    # "\ufeffid" is the BOM character followed by "id"
    bom_path.write_text("\ufeffname\nJosé\n", encoding="utf-8")
    assert CSVLoader(bom_path).load()[0].page_content == "name: José"

    latin1_path = tmp_path / "latin1.csv"
    latin1_path.write_bytes("name\nAndré\n".encode("latin-1"))
    assert (
        CSVLoader(latin1_path, encoding="latin-1").load()[0].page_content
        == "name: André"
    )


def test_raises_for_missing_file_and_missing_header(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        CSVLoader(tmp_path / "missing.csv").load()

    no_header_path = tmp_path / "empty.csv"
    no_header_path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a header row"):
        CSVLoader(no_header_path).load()
