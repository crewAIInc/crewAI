import json
import os
from pathlib import Path
from typing import Any
import unittest
import uuid

import pytest
from crewai.utilities.file_handler import FileHandler, JSONHandler


class TestJSONHandler(unittest.TestCase):
    def setUp(self):
        # Use a unique file name for each test to avoid race conditions in parallel test execution
        unique_id = str(uuid.uuid4())
        self.file_name = f"test_data_{unique_id}.json"
        self.file_path = os.path.join(os.getcwd(), self.file_name)
        self.handler = JSONHandler(self.file_name)

    def tearDown(self):
        if os.path.exists(self.file_path):
            os.remove(self.file_path)

    def test_initialize_file(self):
        assert os.path.exists(self.file_path) is False

        self.handler.initialize_file()

        assert os.path.exists(self.file_path) is True
        assert os.path.getsize(self.file_path) >= 0

    def test_save_and_load(self):
        data = {"key": "value"}
        self.handler.save(data)
        loaded_data = self.handler.load()
        assert loaded_data == data

    def test_rejects_non_json_filename(self):
        with self.assertRaisesRegex(
            ValueError, "Training data filename must end with .json"
        ):
            JSONHandler("training-data")

    def test_rejects_pickle_filename_with_migration_guidance(self):
        with self.assertRaisesRegex(ValueError, "pickle format.*Re-run `crewai train"):
            JSONHandler("trained_agents_data.pkl")

    def test_load_missing_file(self):
        loaded_data = self.handler.load()
        assert loaded_data == {}

    def test_load_corrupted_file(self):
        with open(self.file_path, "w", encoding="utf-8") as file:
            file.write("corrupted data")
            file.flush()
            os.fsync(file.fileno())  # Ensure data is written to disk

        with self.assertRaisesRegex(ValueError, f"invalid JSON: {self.file_path}"):
            self.handler.load()

    def test_load_rejects_non_object_json(self):
        Path(self.file_path).write_text("[]", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "must contain a JSON object"):
            self.handler.load()

    def test_load_binary_file_does_not_execute_it(self):
        marker = Path(self.file_path + ".marker")

        class Exploit:
            def __reduce__(self):
                return (Path(str(marker)).write_text, ("pwned",))

        import pickle

        Path(self.file_path).write_bytes(pickle.dumps(Exploit()))

        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            self.handler.load()
        assert not marker.exists()

    def test_save_serialization_failure_preserves_existing_data(self):
        original = {"key": "value"}
        self.handler.save(original)

        with self.assertRaises(TypeError):
            self.handler.save({"unsupported": object()})

        assert self.handler.load() == original


@pytest.mark.parametrize("kind", ["unsupported", "circular"])
@pytest.mark.parametrize("existing", [False, True])
def test_json_log_serialization_failure_preserves_file(
    tmp_path: Path, kind: str, existing: bool
) -> None:
    path = tmp_path / "logs.json"
    handler = FileHandler(str(path))
    original = None
    if existing:
        handler.log(message="first record")
        original = path.read_bytes()

    metadata: dict[str, Any] = {}
    if kind == "circular":
        metadata["self"] = metadata
    else:
        metadata["unsupported"] = object()

    with pytest.raises(ValueError, match="Failed to log message"):
        handler.log(message="failed record", metadata=metadata)

    if existing:
        assert path.read_bytes() == original
    else:
        assert not path.exists()

    handler.log(message="next record")
    records = json.loads(path.read_text(encoding="utf-8"))
    expected = ["first record", "next record"] if existing else ["next record"]
    assert [record["message"] for record in records] == expected


def test_json_log_appends_serializable_metadata(tmp_path: Path) -> None:
    path = tmp_path / "logs.json"
    handler = FileHandler(str(path))
    handler.log(message="first", metadata={"count": 1})
    handler.log(message="second", metadata={"labels": ["a", "b"]})

    records = json.loads(path.read_text(encoding="utf-8"))
    assert [record["message"] for record in records] == ["first", "second"]
    assert records[0]["metadata"] == {"count": 1}
    assert records[1]["metadata"] == {"labels": ["a", "b"]}
    assert path.read_text(encoding="utf-8").endswith("\n")


@pytest.mark.parametrize(
    "existing",
    ['[{"message": "old"}, CORRUPT', '{"message": "old"}', '"old"', "42"],
)
def test_json_log_refuses_to_overwrite_unusable_existing_file(
    tmp_path: Path, existing: str
) -> None:
    path = tmp_path / "logs.json"
    path.write_text(existing, encoding="utf-8")

    with pytest.raises(ValueError, match="Failed to log message"):
        FileHandler(str(path)).log(message="new record")

    assert path.read_text(encoding="utf-8") == existing
