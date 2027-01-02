import pytest

from backend.app.vector_engine.brute_force import BruteForceIndex


def test_add_vector():
    index = BruteForceIndex()

    index.add("A", [1, 0])

    assert len(index.vectors) == 1
    assert index.ids == ["A"]


def test_search_top_k():
    index = BruteForceIndex()

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])
    index.add("D", [-1, 0])

    results = index.search([1, 0], top_k=2)

    assert len(results) == 2
    assert results[0][0] == "A"
    assert results[1][0] == "B"


def test_search_scores():
    index = BruteForceIndex()

    index.add("A", [1, 0])

    results = index.search([1, 0])

    assert results[0][1] == pytest.approx(1.0)


def test_empty_index():
    index = BruteForceIndex()

    assert index.search([1, 0]) == []


def test_dimension_mismatch():
    index = BruteForceIndex()
    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.search([1, 2, 3])


def test_duplicate_id():
    index = BruteForceIndex()

    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.add("A", [0, 1])


def test_invalid_top_k():
    index = BruteForceIndex()
    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.search([1, 0], top_k=0)
        

def test_save_and_load_index(tmp_path):
    file_path = tmp_path / "brute_force.json"

    index = BruteForceIndex()
    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])

    index.save(file_path)

    loaded_index = BruteForceIndex.load(file_path)

    assert loaded_index.ids == index.ids
    assert len(loaded_index.vectors) == 3

    results = loaded_index.search([1, 0], top_k=2)

    assert results[0][0] == "A"
