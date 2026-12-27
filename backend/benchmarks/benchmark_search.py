
import time
import numpy as np

from backend.app.vector_engine.brute_force import BruteForceIndex
from backend.app.vector_engine.kd_tree import KDTreeIndex


def benchmark(dimension, number_of_vectors=1000, number_of_queries=20):

    rng = np.random.default_rng(42)

    vectors = rng.normal(
        size=(number_of_vectors, dimension)
    )

    queries = rng.normal(size=(number_of_queries, dimension))

    brute = BruteForceIndex()
    kd_tree = KDTreeIndex()

    # Insert the same vectors into both indexes
    for i, vector in enumerate(vectors):
        brute.add(str(i), vector)
        kd_tree.add(str(i), vector)

    # Measure KD-Tree construction + first search
    start = time.perf_counter()
    first_result = kd_tree.search(queries[0], top_k=5)
    build_and_first_search = time.perf_counter() - start

    # Measure repeated KD-Tree queries
    start = time.perf_counter()

    for query in queries[1:]:
        kd_tree.search(query, top_k=5)

    kd_query_time = (
        time.perf_counter() - start
    ) / (number_of_queries - 1)

    # Measure repeated Brute Force queries
    start = time.perf_counter()

    for query in queries:
        brute.search(query, top_k=5)

    brute_query_time = (
        time.perf_counter() - start
    ) / number_of_queries

    # Verify exact results for the first query
    brute_result = brute.search(queries[0], top_k=5)

    assert [x[0] for x in first_result] == [
        x[0] for x in brute_result
    ]

    print(f"\nDimensions: {dimension}")
    print(f"Vectors: {number_of_vectors}")
    print(f"KD-Tree build + first search: {build_and_first_search * 1000:.3f} ms")
    print(f"KD-Tree average query: {kd_query_time * 1000:.3f} ms")
    print(f"Brute Force average query: {brute_query_time * 1000:.3f} ms")
    print("Top-5 correctness: PASSED")


if __name__ == "__main__":

    for dimension in [2, 10, 384]:
        benchmark(dimension)
