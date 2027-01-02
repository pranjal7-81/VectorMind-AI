
import numpy as np
import pytest

from backend.app.vector_engine.hnsw import HNSWIndex


# 1. Random level tests

def test_random_level_is_non_negative():
    index = HNSWIndex()

    for _ in range(100):
        assert index._random_level() >= 0


def test_random_level_returns_integer():
    index = HNSWIndex()

    assert isinstance(index._random_level(), int)


# 2. Node insertion tests

def test_add_first_node():
    index = HNSWIndex()
    index.add("A", [1, 0])

    assert "A" in index.nodes
    assert index.entry_point == "A"
    assert index.dimension == 2


def test_node_has_correct_level_connections():
    index = HNSWIndex()
    index._random_level = lambda: 2

    index.add("A", [1, 0])

    node = index.nodes["A"]

    assert node.level == 2
    assert node.neighbors == {0: [], 1: [], 2: []}


def test_duplicate_id():
    index = HNSWIndex()
    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.add("A", [0, 1])


def test_dimension_mismatch():
    index = HNSWIndex()
    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.add("B", [1, 2, 3])


def test_zero_vector():
    index = HNSWIndex()

    with pytest.raises(ValueError):
        index.add("A", [0, 0])


# 3. Distance tests

def test_distance_identical_vectors():
    index = HNSWIndex()

    a = np.array([1.0, 0.0])
    b = np.array([1.0, 0.0])

    assert index._distance(a, b) == pytest.approx(0.0)


def test_distance_orthogonal_vectors():
    index = HNSWIndex()

    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert index._distance(a, b) == pytest.approx(1.0)


def test_distance_opposite_vectors():
    index = HNSWIndex()

    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    assert index._distance(a, b) == pytest.approx(2.0)


def test_search_layer_finds_nearest_nodes():

    index = HNSWIndex()

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])

    # Manually create graph connections
    index.nodes["A"].neighbors[0] = ["B", "C"]
    index.nodes["B"].neighbors[0] = ["A"]
    index.nodes["C"].neighbors[0] = ["A"]

    query = np.array([1.0, 0.0])

    results = index._search_layer(
        query,
        ["A"],
        ef=3,
        layer=0
    )

    result_ids = [node_id for distance, node_id in results]

    assert result_ids[0] == "A"
    assert len(results) == 3


def test_search_layer_handles_invalid_entry_point():

    index = HNSWIndex()

    results = index._search_layer(
        np.array([1.0, 0.0]),
        ["UNKNOWN"],
        ef=3,
        layer=0
    )

    assert results == []
    

def test_select_neighbors():

    index = HNSWIndex()

    candidates = [
        (0.40, "D"),
        (0.10, "A"),
        (0.25, "C"),
        (0.15, "B"),
        (0.60, "E")
    ]

    selected = index._select_neighbors(candidates, M=3)

    assert selected == ["A", "B", "C"]


def test_greedy_search_moves_to_closer_neighbor():

    index = HNSWIndex()

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])

    index.nodes["A"].neighbors[0] = ["B", "C"]
    index.nodes["B"].neighbors[0] = ["A"]
    index.nodes["C"].neighbors[0] = ["A"]

    query = np.array([0.9, 0.1])

    distance, node_id = index._greedy_search(
        query,
        "A",
        0
    )

    assert node_id == "B"
    
    

def test_add_creates_bidirectional_connections():

    index = HNSWIndex(M=2, ef_construction=10)

    index._random_level = lambda: 0

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])

    assert "B" in index.nodes["A"].neighbors[0]
    assert "A" in index.nodes["B"].neighbors[0]


def test_add_connects_multiple_nodes():

    index = HNSWIndex(M=2, ef_construction=10)

    index._random_level = lambda: 0

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])

    assert len(index.nodes) == 3

    for node in index.nodes.values():
        assert len(node.neighbors[0]) > 0


def test_add_respects_neighbor_limit():

    index = HNSWIndex(M=2, ef_construction=10)

    index._random_level = lambda: 0

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])
    index.add("D", [-1, 0])

    for node in index.nodes.values():
        assert len(node.neighbors[0]) <= index.M



def test_search_returns_nearest_vector():

    index = HNSWIndex(M=2, ef_construction=10, ef_search=10)

    index._random_level = lambda: 0

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])

    results = index.search([1, 0], top_k=2)

    assert results[0][0] == "A"
    assert results[0][1] == 1.0
    assert len(results) == 2


def test_search_returns_empty_for_empty_index():

    index = HNSWIndex()

    results = index.search([1, 0])

    assert results == []


def test_search_rejects_zero_query():

    index = HNSWIndex()

    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.search([0, 0])


def test_search_rejects_wrong_dimensions():

    index = HNSWIndex()

    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.search([1, 0, 0])


def test_search_rejects_invalid_top_k():

    index = HNSWIndex()

    index.add("A", [1, 0])

    with pytest.raises(ValueError):
        index.search([1, 0], top_k=0)
        

def test_save_and_load_hnsw(tmp_path):
    file_path = tmp_path / "hnsw.json"

    index = HNSWIndex(
        M=2,
        ef_construction=10,
        ef_search=10
    )

    index._random_level = lambda: 0

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])

    index.save(file_path)

    loaded_index = HNSWIndex.load(file_path)

    assert loaded_index.M == index.M
    assert loaded_index.entry_point == index.entry_point
    assert loaded_index.max_level == index.max_level
    assert set(loaded_index.nodes) == set(index.nodes)

    results = loaded_index.search([1, 0], top_k=2)

    assert results[0][0] == "A"


def test_hnsw_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        HNSWIndex.load(tmp_path / "missing.json")


def test_hnsw_load_invalid_json(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError):
        HNSWIndex.load(file_path)


def test_hnsw_load_preserves_graph_connections(tmp_path):
    file_path = tmp_path / "hnsw.json"

    index = HNSWIndex(M=2, ef_construction=10)
    index._random_level = lambda: 0

    index.add("A", [1, 0])
    index.add("B", [0.9, 0.1])
    index.add("C", [0, 1])

    index.save(file_path)

    loaded_index = HNSWIndex.load(file_path)

    for vector_id in index.nodes:
        assert (
            loaded_index.nodes[vector_id].neighbors
            == index.nodes[vector_id].neighbors
        )
        

def test_hnsw_search_results_survive_restart(tmp_path):
    file_path = tmp_path / "hnsw.json"

    original = HNSWIndex(
        M=2,
        ef_construction=10,
        ef_search=10
    )

    original._random_level = lambda: 0

    original.add("A", [1, 0])
    original.add("B", [0.9, 0.1])
    original.add("C", [0, 1])
    original.add("D", [-1, 0])

    # Search before saving
    original_results = original.search([1, 0], top_k=3)

    # Save the index
    original.save(file_path)

    # Simulate restart by loading a new object
    restored = HNSWIndex.load(file_path)

    # Search after loading
    restored_results = restored.search([1, 0], top_k=3)

    assert len(original_results) == len(restored_results)

    for original_item, restored_item in zip(
        original_results,
        restored_results
    ):
        assert original_item[0] == restored_item[0]
        assert original_item[1] == pytest.approx(restored_item[1])





