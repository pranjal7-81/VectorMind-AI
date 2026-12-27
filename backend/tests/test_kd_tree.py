
import pytest

from backend.app.vector_engine.kd_tree import KDTreeIndex
from backend.app.vector_engine.brute_force import BruteForceIndex


def create_index():
    index = KDTreeIndex()

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])
    index.add("D", [0.1, 0.9])
    index.add("E", [-1, 0])

    return index


def test_add_vectors():
    index = create_index()

    assert len(index.vectors) == 5
    assert index.dirty is True


def test_search_nearest_vector():
    index = create_index()

    results = index.search([1, 0], top_k=1)

    assert results[0][0] == "A"
    assert results[0][1] == pytest.approx(1.0)


def test_search_top_k():
    index = create_index()

    results = index.search([1, 0], top_k=3)

    assert len(results) == 3
    assert results[0][0] == "A"
    assert results[1][0] == "B"


def test_empty_index():
    index = KDTreeIndex()

    assert index.search([1, 0]) == []


def test_dimension_mismatch():
    index = create_index()

    with pytest.raises(ValueError):
        index.search([1, 2, 3])


def test_duplicate_id():
    index = KDTreeIndex()

    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.add("A", [0, 1])


def test_zero_vector():
    index = KDTreeIndex()

    with pytest.raises(ValueError):
        index.add("A", [0, 0])


def test_invalid_top_k():
    index = create_index()

    with pytest.raises(ValueError):
        index.search([1, 0], top_k=0)


def test_brute_force_comparison():
    kd_index = create_index()
    brute_index = BruteForceIndex()

    for vector_id, vector in zip(
        kd_index.ids,
        kd_index.vectors
    ):
        brute_index.add(vector_id, vector)

    query = [0.8, 0.2]

    kd_results = kd_index.search(query, top_k=3)
    brute_results = brute_index.search(query, top_k=3)

    assert [item[0] for item in kd_results] == [
        item[0] for item in brute_results
    ]

    for kd_result, brute_result in zip(
        kd_results, brute_results
    ):
        assert kd_result[1] == pytest.approx(brute_result[1])
