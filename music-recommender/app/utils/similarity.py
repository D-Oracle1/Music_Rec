"""
Low-level similarity utilities built on NumPy / SciPy.

All functions operate on 2-D float arrays where rows = items.
"""
import numpy as np
from numpy.typing import NDArray


def cosine_similarity_matrix(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Compute the full pairwise cosine similarity matrix for a 2-D array.

    Parameters
    ----------
    matrix : (n, d) array_like
        Each row is a feature vector.

    Returns
    -------
    sim : (n, n) ndarray
        sim[i, j] is the cosine similarity between rows i and j.
        Diagonal is always 1.0.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # Avoid divide-by-zero: replace zero norms with 1 (result will be 0 anyway)
    norms = np.where(norms == 0, 1.0, norms)
    normalised = matrix / norms
    return np.clip(normalised @ normalised.T, 0.0, 1.0)


def cosine_similarity_vector(
    query: NDArray[np.float64],
    matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Compute cosine similarity between a single query vector and every row in matrix.

    Parameters
    ----------
    query  : (d,) array
    matrix : (n, d) array

    Returns
    -------
    scores : (n,) array of cosine similarities in [0, 1].
    """
    query = np.asarray(query, dtype=np.float64).ravel()
    matrix = np.asarray(matrix, dtype=np.float64)

    q_norm = np.linalg.norm(query)
    if q_norm == 0:
        return np.zeros(len(matrix))

    row_norms = np.linalg.norm(matrix, axis=1)
    row_norms = np.where(row_norms == 0, 1.0, row_norms)
    scores = (matrix @ query) / (row_norms * q_norm)
    return np.clip(scores, 0.0, 1.0)


def min_max_normalise(
    scores: NDArray[np.float64],
    eps: float = 1e-9,
) -> NDArray[np.float64]:
    """
    Scale an array to [0, 1].  Returns zeros if all values are identical.
    """
    scores = np.asarray(scores, dtype=np.float64)
    lo, hi = scores.min(), scores.max()
    if hi - lo < eps:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)
