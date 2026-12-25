import numpy as np


def euclidean_distance(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    sq_dist = (
        np.sum(X ** 2, axis=1)[:, None]
        + np.sum(Y ** 2, axis=1)[None, :]
        - 2.0 * X @ Y.T
    )
    return np.sqrt(np.maximum(sq_dist, 0.0))


def cosine_distance(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    x_norm = np.linalg.norm(X, axis=1)
    y_norm = np.linalg.norm(Y, axis=1)
    x_norm[x_norm == 0] = 1.0
    y_norm[y_norm == 0] = 1.0
    similarity = (X @ Y.T) / x_norm[:, None] / y_norm[None, :]
    return(1.0 - similarity)
