import heapq
import numpy as np

from dataclasses import dataclass
from backend.app.vector_engine.metrics import validate_vector


@dataclass
class Node:
    vector_id: str
    vector: np.ndarray
    axis: int
    left: object = None
    right: object = None


class KDTreeIndex:

    def __init__(self):
        self.vectors = []
        self.ids = []
        self.root = None
        self.dimension = None
        self.dirty = False

    def add(self, vector_id, vector):
        vector = validate_vector(vector)

        if len(vector) == 0:
            raise ValueError("Vector cannot be empty")

        if np.linalg.norm(vector) == 0:
            raise ValueError("Zero vectors are not allowed")

        if vector_id in self.ids:
            raise ValueError("Vector ID already exists")

        if self.dimension is not None:
            if len(vector) != self.dimension:
                raise ValueError("Vector dimensions must match")

        self.dimension = len(vector)

        normalized = vector / np.linalg.norm(vector)

        self.ids.append(vector_id)
        self.vectors.append(normalized)

        self.dirty = True

    def _build_tree(self, points, depth=0):

        if not points:
            return None

        axis = depth % self.dimension

        points.sort(key=lambda item: item[1][axis])

        median = len(points) // 2

        vector_id, vector = points[median]

        node = Node(vector_id, vector, axis)

        node.left = self._build_tree(
            points[:median], depth + 1
        )

        node.right = self._build_tree(
            points[median + 1:], depth + 1
        )

        return node

    def _rebuild(self):

        points = list(zip(self.ids, self.vectors))

        self.root = self._build_tree(points)

        self.dirty = False

    def search(self, query, top_k=3):

        query = validate_vector(query)

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self.vectors:
            return []

        if len(query) != self.dimension:
            raise ValueError("Query dimensions must match stored vectors")

        query_norm = np.linalg.norm(query)

        if query_norm == 0:
            raise ValueError("Zero query vectors are not allowed")

        query = query / query_norm

        if self.dirty:
            self._rebuild()

        heap = []
        counter = 0

        def search_node(node):

            nonlocal counter

            if node is None:
                return

            distance = float(
                np.sum((query - node.vector) ** 2)
            )

            if len(heap) < top_k:
                heapq.heappush(
                    heap,
                    (-distance, counter, node.vector_id)
                )
                counter += 1

            elif distance < -heap[0][0]:
                heapq.heapreplace(
                    heap,
                    (-distance, counter, node.vector_id)
                )
                counter += 1

            axis = node.axis

            difference = query[axis] - node.vector[axis]

            if difference < 0:
                near = node.left
                far = node.right
            else:
                near = node.right
                far = node.left

            search_node(near)

            if (
                len(heap) < top_k
                or difference ** 2 < -heap[0][0]
            ):
                search_node(far)

        search_node(self.root)

        results = []

        for negative_distance, _, vector_id in heap:
            distance_squared = -negative_distance

            score = 1 - (distance_squared / 2)

            results.append((vector_id, score))

        results.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return results  