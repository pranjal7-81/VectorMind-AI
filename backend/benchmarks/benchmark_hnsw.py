
import time
import numpy as np

from backend.app.vector_engine.brute_force import BruteForceIndex
from backend.app.vector_engine.hnsw import HNSWIndex


def calculate_recall(actual, predicted):

    actual_ids = set(actual)
    predicted_ids = set(predicted)

    return len(actual_ids.intersection(predicted_ids)) / len(actual_ids)


def main():

    rng = np.random.default_rng(42)

    # Generate random dataset
    num_vectors = 500
    dimensions = 64
    num_queries = 30
    top_k = 10

    vectors = rng.random((num_vectors, dimensions))
    queries = rng.random((num_queries, dimensions))

    brute = BruteForceIndex()

    hnsw = HNSWIndex(
        M=8,
        ef_construction=100,
        ef_search=200
    )

    # Insert vectors into both indexes
    for i, vector in enumerate(vectors):

        vector_id = str(i)

        brute.add(vector_id, vector)
        hnsw.add(vector_id, vector)

    # Measure Brute Force search time
    brute_times = []
    hnsw_times = []
    recall_scores = []

    for query in queries:

        start = time.perf_counter()

        brute_results = brute.search(query, top_k=top_k)

        brute_times.append(
            time.perf_counter() - start
        )

        start = time.perf_counter()

        hnsw_results = hnsw.search(query, top_k=top_k)

        hnsw_times.append(
            time.perf_counter() - start
        )

        actual_ids = [
            vector_id for vector_id, score in brute_results
        ]

        predicted_ids = [
            vector_id for vector_id, score in hnsw_results
        ]

        recall = calculate_recall(
            actual_ids,
            predicted_ids
        )

        recall_scores.append(recall)

    # Calculate average metrics
    average_recall = np.mean(recall_scores)

    average_brute_time = np.mean(brute_times) * 1000
    average_hnsw_time = np.mean(hnsw_times) * 1000

    print("\n========== HNSW BENCHMARK ==========")

    print(f"Vectors: {num_vectors}")
    print(f"Dimensions: {dimensions}")
    print(f"Queries: {num_queries}")
    print(f"Top K: {top_k}")

    print("-----------------------------------")

    print(f"Average Recall@{top_k}: {average_recall:.4f}")

    print(
        f"Brute Force Average Query Time: "
        f"{average_brute_time:.4f} ms"
    )

    print(
        f"HNSW Average Query Time: "
        f"{average_hnsw_time:.4f} ms"
    )

    if average_hnsw_time > 0:

        speedup = average_brute_time / average_hnsw_time

        print(f"Speedup: {speedup:.2f}x")

    print("===================================")


if __name__ == "__main__":
    main()
