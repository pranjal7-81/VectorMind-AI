
import json
import numpy as np
import pytest

from backend.app.vector_engine.storage import VectorStorage


def test_save_vectors(tmp_path):
    file_path = tmp_path / "vectors.json"

    ids = ["A", "B", "C"]
    vectors = [
        [1, 0],
        [0.9, 0.1],
        [0, 1]
    ]

    result = VectorStorage.save_vectors(file_path, ids, vectors)

    assert result is True
    assert file_path.exists()


def test_saved_data_is_correct(tmp_path):
    file_path = tmp_path / "vectors.json"

    ids = ["A", "B"]
    vectors = [
        [1, 0],
        [0, 1]
    ]

    VectorStorage.save_vectors(file_path, ids, vectors)

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["schema_version"] == 1
    assert data["dimension"] == 2
    assert data["vectors"][0]["id"] == "A"
    assert data["vectors"][0]["values"] == [1.0, 0.0]


def test_save_creates_parent_directory(tmp_path):
    file_path = tmp_path / "new_folder" / "vectors.json"

    VectorStorage.save_vectors(
        file_path,
        ["A"],
        [[1, 0]]
    )

    assert file_path.exists()


def test_save_rejects_mismatched_lengths(tmp_path):
    file_path = tmp_path / "vectors.json"

    with pytest.raises(ValueError):
        VectorStorage.save_vectors(
            file_path,
            ["A", "B"],
            [[1, 0]]
        )


def test_save_rejects_duplicate_ids(tmp_path):
    file_path = tmp_path / "vectors.json"

    with pytest.raises(ValueError):
        VectorStorage.save_vectors(
            file_path,
            ["A", "A"],
            [[1, 0], [0, 1]]
        )


def test_save_rejects_different_dimensions(tmp_path):
    file_path = tmp_path / "vectors.json"

    with pytest.raises(ValueError):
        VectorStorage.save_vectors(
            file_path,
            ["A", "B"],
            [[1, 0], [1, 0, 0]]
        )


def test_save_rejects_nan_values(tmp_path):
    file_path = tmp_path / "vectors.json"

    with pytest.raises(ValueError):
        VectorStorage.save_vectors(
            file_path,
            ["A"],
            [[1, float("nan")]]
        )


def test_save_empty_vectors(tmp_path):
    file_path = tmp_path / "vectors.json"

    result = VectorStorage.save_vectors(file_path, [], [])

    assert result is True

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["dimension"] is None
    assert data["vectors"] == []
    

def test_load_vectors(tmp_path):
    file_path = tmp_path / "vectors.json"

    ids = ["A", "B"]
    vectors = [[1, 0], [0, 1]]

    VectorStorage.save_vectors(file_path, ids, vectors)

    loaded_ids, loaded_vectors = VectorStorage.load_vectors(file_path)

    assert loaded_ids == ids
    assert np.allclose(loaded_vectors, vectors)


def test_load_missing_file(tmp_path):
    file_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        VectorStorage.load_vectors(file_path)


def test_load_invalid_json(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError):
        VectorStorage.load_vectors(file_path)


def test_load_empty_storage(tmp_path):
    file_path = tmp_path / "empty.json"

    VectorStorage.save_vectors(file_path, [], [])

    ids, vectors = VectorStorage.load_vectors(file_path)

    assert ids == []
    assert vectors == []

def test_save_rejects_non_string_ids(tmp_path):
    file_path = tmp_path / "vectors.json"

    with pytest.raises(ValueError):
        VectorStorage.save_vectors(
            file_path,
            [123],
            [[1, 2, 3]]
        )