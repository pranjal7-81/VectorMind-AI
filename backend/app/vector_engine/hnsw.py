
import numpy as np
import random
import heapq

from dataclasses import dataclass, field
from backend.app.vector_engine.metrics import validate_vector


@dataclass
class HNSWNode:
    vector_id: str
    vector: np.ndarray
    level: int
    neighbors: dict = field(default_factory=dict)


class HNSWIndex:

    def __init__(self, M=16, ef_construction=200, ef_search=50):

        if M < 2:
            raise ValueError("M must be at least 2")

        if ef_construction < M:
            raise ValueError("ef_construction must be >= M")

        if ef_search < 1:
            raise ValueError("ef_search must be positive")

        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        self.nodes = {}
        self.entry_point = None
        self.max_level = -1
        self.dimension = None

    # Generate a random level for a new node
    def _random_level(self):

        ml = 1 / np.log(self.M)

        random_value = max(
            random.random(),
            np.finfo(float).tiny
        )

        return int(-np.log(random_value) * ml)

    # Insert a new vector
    def add(self, vector_id, vector):

        vector = validate_vector(vector)

        if len(vector) == 0:
            raise ValueError("Vector cannot be empty")

        norm = np.linalg.norm(vector)

        if norm == 0:
            raise ValueError("Zero vectors are not allowed")

        if vector_id in self.nodes:
            raise ValueError("Vector ID already exists")

        if self.dimension is not None and len(vector) != self.dimension:
            raise ValueError("Vector dimensions must match")

        self.dimension = len(vector)

        vector = vector / norm

        level = self._random_level()

        node = HNSWNode(
            vector_id=vector_id,
            vector=vector,
            level=level,
            neighbors={
                layer: [] for layer in range(level + 1)
            }
        )

        self.nodes[vector_id] = node

        if self.entry_point is None:
            self.entry_point = vector_id
            self.max_level = level

    # Calculate cosine distance
    def _distance(self, vector_a, vector_b):

        similarity = np.dot(vector_a, vector_b)

        return float(1 - similarity)

    # Search for nearest nodes in a particular graph layer
    def _search_layer(self, query, entry_points, ef, layer):

        visited = set()

        # Min-heap: closest candidate first
        candidates = []

        # Max-heap: farthest retained result first
        results = []

        for entry_id in entry_points:

            if entry_id not in self.nodes:
                continue

            node = self.nodes[entry_id]

            if layer not in node.neighbors:
                continue

            distance = self._distance(query, node.vector)

            heapq.heappush(
                candidates,
                (distance, entry_id)
            )

            heapq.heappush(
                results,
                (-distance, entry_id)
            )

            visited.add(entry_id)

        while candidates:

            current_distance, current_id = heapq.heappop(
                candidates
            )

            worst_distance = -results[0][0]

            if len(results) >= ef and current_distance > worst_distance:
                break

            current_node = self.nodes[current_id]

            for neighbor_id in current_node.neighbors.get(layer, []):

                if neighbor_id in visited:
                    continue

                visited.add(neighbor_id)

                neighbor = self.nodes[neighbor_id]

                distance = self._distance(
                    query,
                    neighbor.vector
                )

                worst_distance = -results[0][0]

                if len(results) < ef or distance < worst_distance:

                    heapq.heappush(
                        candidates,
                        (distance, neighbor_id)
                    )

                    heapq.heappush(
                        results,
                        (-distance, neighbor_id)
                    )

                    if len(results) > ef:
                        heapq.heappop(results)

        return sorted(
            [
                (-distance, node_id)
                for distance, node_id in results
            ]
        )

    # Select the M closest neighbours
    def _select_neighbors(self, candidates, M):

        candidates = sorted(
            candidates,
            key=lambda item: item[0]
        )

        selected = candidates[:M]

        return [
            node_id
            for distance, node_id in selected
        ]

    # Greedy search at a particular graph layer
    def _greedy_search(self, query, entry_id, layer):

        current_id = entry_id

        current_distance = self._distance(
            query,
            self.nodes[current_id].vector
        )

        while True:

            current_node = self.nodes[current_id]

            best_id = current_id
            best_distance = current_distance

            for neighbor_id in current_node.neighbors.get(layer, []):

                neighbor = self.nodes[neighbor_id]

                distance = self._distance(
                    query,
                    neighbor.vector
                )

                if distance < best_distance:

                    best_distance = distance
                    best_id = neighbor_id

            if best_id == current_id:
                break

            current_id = best_id
            current_distance = best_distance

        return current_distance, current_id
