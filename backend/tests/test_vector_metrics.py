import pytest

from backend.app.vector_engine.metrics import (
    dot_product,
    magnitude,
    cosine_similarity,
    euclidean_distance,
    manhattan_distance
)


def test_dot_product():
    assert dot_product([1, 2], [3, 4]) == 11


def test_magnitude():
    assert magnitude([3, 4]) == 5


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1)


def test_euclidean_distance():
    assert euclidean_distance([1, 2], [3, 4]) == pytest.approx(2.828427)


def test_manhattan_distance():
    assert manhattan_distance([1, 2], [3, 4]) == 4


def test_dimension_mismatch():
    with pytest.raises(ValueError):
        dot_product([1, 2], [1, 2, 3])


def test_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 2])