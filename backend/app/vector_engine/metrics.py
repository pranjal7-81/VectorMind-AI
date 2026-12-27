import numpy as np


def validate_vector(vector):
    vector = np.asarray(vector, dtype=float)

    if vector.ndim != 1:
        raise ValueError("Vector must be one-dimensional")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Vector must contain finite numbers")

    return vector


def validate_pair(vector_a, vector_b):
    a = validate_vector(vector_a)
    b = validate_vector(vector_b)

    if len(a) != len(b):
        raise ValueError("Vectors must have the same dimensions")

    return a, b


def dot_product(vector_a, vector_b):
    a, b = validate_pair(vector_a, vector_b)
    return float(np.dot(a, b))


def magnitude(vector):
    vector = validate_vector(vector)
    return float(np.linalg.norm(vector))


def cosine_similarity(vector_a, vector_b):
    a, b = validate_pair(vector_a, vector_b)

    denominator = magnitude(a) * magnitude(b)

    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")

    return float(np.dot(a, b) / denominator)


def euclidean_distance(vector_a, vector_b):
    a, b = validate_pair(vector_a, vector_b)
    return float(np.linalg.norm(a - b))


def manhattan_distance(vector_a, vector_b):
    a, b = validate_pair(vector_a, vector_b)
    return float(np.sum(np.abs(a - b)))