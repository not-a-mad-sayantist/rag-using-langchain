import json
from pathlib import Path

import pytest

from loaders.json_loader import JsonLoader


def test_loads_json_string() -> None:
    document = JsonLoader(json_string='{"name": "José", "role": "engineer"}').load()[
        0
    ]

    assert json.loads(document.page_content) == {"name": "José", "role": "engineer"}
    assert document.metadata == {"source": "<json_string>", "row": 1}


def test_treats_json_string_passed_as_file_path_as_a_path() -> None:
    with pytest.raises(FileNotFoundError, match="JSON file not found"):
        JsonLoader('{"name": "Alice"}').load()


def test_loads_json_file_with_selected_content_and_metadata(tmp_path: Path) -> None:
    json_path = tmp_path / "person.json"
    json_path.write_text(
        '{"id": 7, "name": "Alice", "role": "engineer"}',
        encoding="utf-8",
    )

    document = JsonLoader(
        json_path,
        content_fields=["name", "role"],
        metadata_fields=["id"],
    ).load()[0]

    assert json.loads(document.page_content) == {"name": "Alice", "role": "engineer"}
    assert document.metadata == {"id": 7, "source": str(json_path), "row": 1}


def test_loads_array_as_one_document_per_item() -> None:
    documents = JsonLoader(
        json_string='[{"name": "Alice"}, {"name": "Bob"}]'
    ).load()

    assert [json.loads(document.page_content) for document in documents] == [
        {"name": "Alice"},
        {"name": "Bob"},
    ]
    assert [document.metadata["row"] for document in documents] == [1, 2]


def test_file_records_are_yielded_before_the_entire_json_is_parsed(
    tmp_path: Path,
) -> None:
    json_path = tmp_path / "streamed.json"
    json_path.write_text(
        '[{"name": "Alice"},' + (" " * 100_000) + "invalid]",
        encoding="utf-8",
    )

    documents = iter(JsonLoader(json_path).lazy_load())
    first_document = next(documents)

    assert json.loads(first_document.page_content) == {"name": "Alice"}
    with pytest.raises(ValueError, match="Invalid JSON"):
        next(documents)


def test_records_path_selects_nested_records_and_dot_paths_select_fields() -> None:
    document = JsonLoader(
        json_string=(
            '{"data": {"records": [{"person": {"name": "Alice"}, "id": 1}]}}'
        ),
        records_path="$.data.records",
        content_fields=["person.name"],
        metadata_fields=["id"],
    ).load()[0]

    assert json.loads(document.page_content) == {"person.name": "Alice"}
    assert document.metadata == {
        "id": 1,
        "source": "<json_string>",
        "row": 1,
    }


def test_preserves_explicit_null_and_omits_missing_fields() -> None:
    document = JsonLoader(
        json_string='{"explicit_null": null}',
        content_fields=["explicit_null", "missing"],
        metadata_fields=["explicit_null", "missing"],
    ).load()[0]

    assert json.loads(document.page_content) == {"explicit_null": None}
    assert document.metadata == {
        "explicit_null": None,
        "source": "<json_string>",
        "row": 1,
    }


@pytest.mark.parametrize(
    ("json_string", "expected"),
    [
        ("42", 42),
        ("true", True),
        ('"hello"', "hello"),
        ("null", None),
    ],
)
def test_loads_scalar_json_values(json_string: str, expected: object) -> None:
    document = JsonLoader(json_string=json_string).load()[0]

    assert json.loads(document.page_content) == expected


def test_records_path_supports_numeric_array_indexes() -> None:
    document = JsonLoader(
        json_string=(
            '{"groups": [{"records": [{"name": "first"}]}, '
            '{"records": [{"name": "selected"}]}]}'
        ),
        records_path="groups.1.records",
    ).load()[0]

    assert json.loads(document.page_content) == {"name": "selected"}


def test_recursively_loads_json_files_case_insensitively_in_sorted_order(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "a.json").write_text('{"name": "Alice"}', encoding="utf-8")
    (nested / "b.JsOn").write_text('{"name": "Bob"}', encoding="utf-8")
    (nested / "ignored.txt").write_text('{"name": "Ignored"}', encoding="utf-8")

    documents = JsonLoader(tmp_path).load()

    assert [json.loads(document.page_content)["name"] for document in documents] == [
        "Alice",
        "Bob",
    ]
    assert [Path(document.metadata["source"]).name for document in documents] == [
        "a.json",
        "b.JsOn",
    ]


def test_empty_directory_yields_no_documents(tmp_path: Path) -> None:
    assert JsonLoader(tmp_path).load() == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (FileNotFoundError("gone"), "JSON directory not found"),
        (PermissionError("denied"), "Permission denied while traversing JSON directory"),
    ],
)
def test_directory_traversal_errors_are_contextualized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: OSError,
    message: str,
) -> None:
    def fail_scandir(_path: str | Path) -> None:
        raise error

    monkeypatch.setattr("loaders.json_loader.os.scandir", fail_scandir)

    with pytest.raises(type(error), match=message):
        JsonLoader(tmp_path).load()


def test_supports_bom_and_configured_encodings(tmp_path: Path) -> None:
    bom_path = tmp_path / "bom.json"
    bom_path.write_text('\ufeff{"name": "José"}', encoding="utf-8")
    assert json.loads(JsonLoader(bom_path).load()[0].page_content) == {
        "name": "José"
    }

    latin1_path = tmp_path / "latin1.json"
    latin1_path.write_bytes('{"name": "André"}'.encode("latin-1"))
    assert json.loads(
        JsonLoader(latin1_path, encoding="latin-1").load()[0].page_content
    ) == {"name": "André"}


def test_raises_for_invalid_json_and_missing_file(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text("{invalid}", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        JsonLoader(invalid_path).load()

    with pytest.raises(FileNotFoundError, match="JSON file not found"):
        JsonLoader(tmp_path / "missing.json").load()


def test_validates_input_and_records_path() -> None:
    with pytest.raises(ValueError, match="Either file_path or json_string"):
        JsonLoader()
    with pytest.raises(ValueError, match="either file_path or json_string"):
        JsonLoader("data.json", json_string="{}")
    with pytest.raises(ValueError, match="records_path not found"):
        JsonLoader(json_string="{}", records_path="records").load()
    with pytest.raises(ValueError, match="must point to a JSON array"):
        JsonLoader(json_string='{"records": {}}', records_path="records").load()


@pytest.mark.parametrize("reserved_field", ["source", "row"])
def test_rejects_reserved_metadata_fields(reserved_field: str) -> None:
    with pytest.raises(ValueError, match="metadata_fields cannot include reserved"):
        JsonLoader(json_string="{}", metadata_fields=[reserved_field])
