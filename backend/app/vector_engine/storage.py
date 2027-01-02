
import json
import numpy as np
from pathlib import Path


class VectorStorage:

    SCHEMA_VERSION = 1

    @staticmethod
    def save_vectors(file_path, ids, vectors):

        if len(ids) != len(vectors):
            raise ValueError("IDs and vectors must have the same length")
        for vector_id in ids:
            if not isinstance(vector_id, str) or not vector_id:
                raise ValueError("Vector IDs must be non-empty strings")

        
        
        if len(ids) != len(set(ids)):
            raise ValueError("Vector IDs must be unique")

        validated_vectors = []
        dimension = None

        for vector in vectors:

            vector = np.asarray(vector, dtype=float)

            if vector.ndim != 1 or len(vector) == 0:
                raise ValueError("Vectors must be non-empty and one-dimensional")

            if not np.all(np.isfinite(vector)):
                raise ValueError("Vectors must contain finite numbers")

            if dimension is None:
                dimension = len(vector)

            elif len(vector) != dimension:
                raise ValueError("All vectors must have the same dimensions")

            validated_vectors.append(vector.tolist())

        data = {
            "schema_version": VectorStorage.SCHEMA_VERSION,
            "dimension": dimension,
            "vectors": [
                {
                    "id": vector_id,
                    "values": vector
                }
                for vector_id, vector in zip(ids, validated_vectors)
            ]
        }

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
    
    
    @staticmethod
    def load_vectors(file_path):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError("Storage file not found")

        try:
            with file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON storage file") from exc

        if not isinstance(data, dict):
            raise ValueError("Invalid storage format")

        if data.get("schema_version") != VectorStorage.SCHEMA_VERSION:
            raise ValueError("Unsupported storage version")

        if "vectors" not in data or not isinstance(data["vectors"], list):
            raise ValueError("Invalid vectors data")

        ids = []
        vectors = []
        dimension = data.get("dimension")

        for item in data["vectors"]:

            if not isinstance(item, dict):
                raise ValueError("Invalid vector entry")

            if "id" not in item or "values" not in item:
                raise ValueError("Vector entry is missing required fields")

            vector_id = item["id"]

            if not isinstance(vector_id, str) or not vector_id:
                raise ValueError("Invalid vector ID")

            if vector_id in ids:
                raise ValueError("Duplicate vector ID")

            vector = np.asarray(item["values"], dtype=float)

            if vector.ndim != 1 or len(vector) == 0:
                raise ValueError("Invalid vector dimensions")

            if not np.all(np.isfinite(vector)):
                raise ValueError("Vector contains invalid numbers")

            if len(ids) == 0 and dimension != len(vector):
                raise ValueError("Stored dimension does not match vectors")

            if len(vector) != dimension:
                raise ValueError("Inconsistent vector dimensions")

            ids.append(vector_id)
            vectors.append(vector)

        if not vectors and dimension is not None:
            raise ValueError("Invalid dimension for empty storage")

        if vectors and (
            not isinstance(dimension, int) or isinstance(dimension, bool)
        ):
            raise ValueError("Invalid stored dimension")

        return ids, vectors

