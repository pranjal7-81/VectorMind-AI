import numpy as np

from backend.app.vector_engine.metrics import (
    validate_vector,
    cosine_similarity
)


class BruteForceIndex:

    def __init__(self):
        self.vectors = []
        self.ids = []

    def add(self, vector_id, vector):
        vector = validate_vector(vector)

        if len(self.vectors) > 0:
            if len(vector) != len(self.vectors[0]):
                raise ValueError("All vectors must have the same dimensions")

        if vector_id in self.ids:
            raise ValueError("Vector ID already exists")

        self.ids.append(vector_id)
        self.vectors.append(vector)

    def search(self, query, top_k=3):
        query = validate_vector(query)

        if not self.vectors:
            return []

        if len(query) != len(self.vectors[0]):
            raise ValueError("Query dimensions must match stored vectors")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        scores = []

        for vector_id, vector in zip(self.ids, self.vectors):
            score = cosine_similarity(query, vector)

            scores.append((vector_id, score))

        scores.sort(key=lambda item: item[1], reverse=True)

        return scores[:top_k]
    
    
    def save(self, file_path):
        from backend.app.vector_engine.storage import VectorStorage

        return VectorStorage.save_vectors(
            file_path,
            self.ids,
            self.vectors
        )
        
    
    @classmethod
    def load(cls, file_path):
        from backend.app.vector_engine.storage import VectorStorage

        ids, vectors = VectorStorage.load_vectors(file_path)

        index = cls()

        for vector_id, vector in zip(ids, vectors):
            index.add(vector_id, vector)

        return index

