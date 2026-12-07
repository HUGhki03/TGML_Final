"""Training-only PHATE geometry and nearest-neighbor extension to new windows."""

import numpy as np
from sklearn.neighbors import NearestNeighbors


def phate_reference(X: np.ndarray, seed: int, cfg: dict) -> np.ndarray:
    """Fit PHATE on the (n, p) training inputs.

    Returns
    -------
    np.ndarray
        (n, 2) float64 coordinates with zero mean and unit RMS radius.
    """
    from phate import PHATE

    params = cfg["phate"]
    phate = PHATE(
        n_components=params["n_components"],
        knn=params["knn"],
        decay=params["decay"],
        t=params["t"],
        mds_solver=params["mds_solver"],
        random_state=seed,
        n_jobs=1,
        verbose=0,
    )
    y = np.asarray(phate.fit_transform(X), dtype=np.float64)
    centered = y - y.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    if not np.isfinite(rms) or rms == 0:
        raise ValueError("PHATE reference must have a finite, positive RMS radius")
    return centered / rms


def embed_out_of_sample(
    X_train: np.ndarray, Y_train: np.ndarray, X_new: np.ndarray, k: int = 5
) -> np.ndarray:
    """Extend (n, d) training coordinates to (m, d) held-out coordinates.

    Neighbors are selected by Euclidean distance between (n, p) training
    inputs and (m, p) held-out inputs.
    """
    y = np.asarray(Y_train, dtype=np.float64)
    if y.ndim != 2 or len(y) != len(X_train):
        raise ValueError("Y_train must contain one coordinate row per training input")
    neighbors = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(X_train)
    indices = neighbors.kneighbors(X_new, return_distance=False)
    return y[indices].mean(axis=1)
