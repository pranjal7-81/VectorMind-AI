import json
from pathlib import Path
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
    
    # Insert a vector and connect it to nearby nodes
    
    # Insert a vector and connect it to nearby nodes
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

        # Normalize vector for cosine distance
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

        # First node becomes the entry point
        if self.entry_point is None:

            self.nodes[vector_id] = node
            self.entry_point = vector_id
            self.max_level = level

            return

        current_entry = self.entry_point
        old_max_level = self.max_level

        self.nodes[vector_id] = node

        # Greedy descent through upper layers
        for layer in range(old_max_level, level, -1):

            _, current_entry = self._greedy_search(
                vector,
                current_entry,
                layer
            )

        # Maintain entry points as a list of IDs
        entry_points = [current_entry]

        # Connect the new node to existing nodes
        for layer in range(min(level, old_max_level), -1, -1):

            candidates = self._search_layer(
                vector,
                entry_points,
                self.ef_construction,
                layer
            )

            # Select closest M neighbours
            selected = self._select_neighbors(
                candidates,
                self.M
            )

            # Connect new node to selected neighbours
            node.neighbors[layer] = selected

            # Create reverse connections
            for neighbor_id in selected:

                neighbor = self.nodes[neighbor_id]

                if vector_id not in neighbor.neighbors[layer]:
                    neighbor.neighbors[layer].append(vector_id)

                # Prune if neighbour count exceeds M
                if len(neighbor.neighbors[layer]) > self.M:

                    neighbor_candidates = []

                    for candidate_id in neighbor.neighbors[layer]:

                        candidate = self.nodes[candidate_id]

                        distance = self._distance(
                            neighbor.vector,
                            candidate.vector
                        )

                        neighbor_candidates.append(
                            (distance, candidate_id)
                        )

                    neighbor.neighbors[layer] = self._select_neighbors(
                        neighbor_candidates,
                        self.M
                    )

            # Keep candidate IDs as a flat list
            if candidates:
                entry_points = [
                    candidate_id
                    for _, candidate_id in candidates
                ]
            else:
                entry_points = [current_entry]

        # Update entry point if new node has a higher level
        if level > old_max_level:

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


    # Search for the top-k most similar vectors
    def search(self, query, top_k=3):

        query = validate_vector(query)

        if len(query) == 0:
            raise ValueError("Query vector cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self.nodes:
            return []

        if len(query) != self.dimension:
            raise ValueError("Query dimensions must match stored vectors")

        norm = np.linalg.norm(query)

        if norm == 0:
            raise ValueError("Zero query vectors are not allowed")

        # Normalize query for cosine similarity
        query = query / norm

        # Start from the current entry point
        current_entry = self.entry_point

        # Greedily navigate through upper layers
        for layer in range(self.max_level, 0, -1):

            _, current_entry = self._greedy_search(
                query,
                current_entry,
                layer
            )

        # Perform broader search at layer 0
        candidates = self._search_layer(
            query,
            [current_entry],
            max(self.ef_search, top_k),
            0
        )

        # Convert cosine distance into similarity
        results = []

        for distance, vector_id in candidates:

            similarity = 1 - distance

            results.append(
                (vector_id, similarity)
            )

        return results[:top_k]
    
    
    def save(self, file_path):

        data = {
            "schema_version": 1,
            "config": {
                "M": self.M,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search
            },
            "entry_point": self.entry_point,
            "max_level": self.max_level,
            "dimension": self.dimension,
            "nodes": []
        }

        for vector_id, node in self.nodes.items():

            if not isinstance(vector_id, str):
                raise ValueError("HNSW vector IDs must be strings for JSON storage")

            data["nodes"].append({
                "vector_id": vector_id,
                "vector": node.vector.tolist(),
                "level": node.level,
                "neighbors": {
                    str(layer): neighbors
                    for layer, neighbors in node.neighbors.items()
                }
            })

        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = file_path.with_name(file_path.name + ".tmp")

        try:
            with temp_path.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=4)

            temp_path.replace(file_path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

        return True
    
    
    
    @classmethod
    def load(cls, file_path):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError("HNSW storage file not found")

        try:
            with file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid HNSW JSON file") from exc

        if not isinstance(data, dict):
            raise ValueError("Invalid HNSW storage format")

        if data.get("schema_version") != 1:
            raise ValueError("Unsupported HNSW storage version")

        config = data.get("config")

        if not isinstance(config, dict):
            raise ValueError("Invalid HNSW configuration")

        try:
            index = cls(
                M=config["M"],
                ef_construction=config["ef_construction"],
                ef_search=config["ef_search"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid HNSW configuration") from exc

        nodes_data = data.get("nodes")

        if not isinstance(nodes_data, list):
            raise ValueError("Invalid HNSW nodes data")

        for item in nodes_data:

            if not isinstance(item, dict):
                raise ValueError("Invalid HNSW node")

            vector_id = item.get("vector_id")
            level = item.get("level")
            neighbors = item.get("neighbors")

            if not isinstance(vector_id, str) or not vector_id:
                raise ValueError("Invalid HNSW vector ID")

            if vector_id in index.nodes:
                raise ValueError("Duplicate HNSW vector ID")

            if (
                not isinstance(level, int)
                or isinstance(level, bool)
                or level < 0
            ):
                raise ValueError("Invalid HNSW node level")

            vector = validate_vector(item.get("vector", []))

            if len(vector) == 0:
                raise ValueError("Empty HNSW vector")

            if index.dimension is None:
                index.dimension = len(vector)

            if len(vector) != index.dimension:
                raise ValueError("Inconsistent HNSW vector dimensions")

            norm = np.linalg.norm(vector)

            if norm == 0 or not np.isclose(norm, 1.0):
                raise ValueError("Stored HNSW vectors must be normalized")

            if not isinstance(neighbors, dict):
                raise ValueError("Invalid HNSW neighbour data")

            expected_layers = {str(i) for i in range(level + 1)}

            if set(neighbors.keys()) != expected_layers:
                raise ValueError("Invalid HNSW neighbour layers")

            parsed_neighbors = {}

            for layer_key, neighbor_ids in neighbors.items():

                layer = int(layer_key)

                if not isinstance(neighbor_ids, list):
                    raise ValueError("Invalid neighbour list")

                if len(neighbor_ids) > index.M:
                    raise ValueError("HNSW neighbour limit exceeded")

                if len(neighbor_ids) != len(set(neighbor_ids)):
                    raise ValueError("Duplicate neighbour IDs")

                if vector_id in neighbor_ids:
                    raise ValueError("Node cannot be its own neighbour")

                if not all(isinstance(n, str) for n in neighbor_ids):
                    raise ValueError("Invalid neighbour ID")

                parsed_neighbors[layer] = neighbor_ids

            index.nodes[vector_id] = HNSWNode(
                vector_id=vector_id,
                vector=vector,
                level=level,
                neighbors=parsed_neighbors
            )

        entry_point = data.get("entry_point")
        max_level = data.get("max_level")
        dimension = data.get("dimension")

        if not index.nodes:

            if entry_point is not None or max_level != -1:
                raise ValueError("Invalid empty HNSW index")

            if dimension is not None:
                raise ValueError("Invalid empty index dimension")

        else:

            if entry_point not in index.nodes:
                raise ValueError("Invalid HNSW entry point")

            if (
                not isinstance(max_level, int)
                or isinstance(max_level, bool)
                or max_level < 0
            ):
                raise ValueError("Invalid HNSW maximum level")

            actual_max_level = max(
                node.level for node in index.nodes.values()
            )

            if max_level != actual_max_level:
                raise ValueError("HNSW maximum level mismatch")

            if index.nodes[entry_point].level != max_level:
                raise ValueError("Entry point level mismatch")

            if dimension != index.dimension:
                raise ValueError("HNSW dimension mismatch")

            for node in index.nodes.values():
                for layer, neighbor_ids in node.neighbors.items():

                    for neighbor_id in neighbor_ids:

                        if neighbor_id not in index.nodes:
                            raise ValueError("Unknown HNSW neighbour")

                        if index.nodes[neighbor_id].level < layer:
                            raise ValueError("Invalid HNSW neighbour level")

        index.entry_point = entry_point
        index.max_level = max_level
        index.dimension = dimension

        return index


