"""Small, tested NumPy/SciPy implementations of the specified analysis methods.

No learned parameters or patient data are stored in this module.
"""
from __future__ import annotations
import numpy as np
from scipy.cluster.vq import vq
from scipy.spatial.distance import cdist


def fit_pca(x):
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=0)
    centered = x - mean
    covariance = centered.T @ centered / (len(x) - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, components = np.maximum(values[order], 0), vectors[:, order].T
    for row in components:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    ratio = values / values.sum()
    return {"mean": mean, "components": components, "explained_variance": values,
            "explained_variance_ratio": ratio,
            "n_components_80": int(np.searchsorted(np.cumsum(ratio), .8) + 1)}


def transform_pca(x, model, count=None):
    return (x - model["mean"]) @ model["components"][:count].T


def _kmeans_plus_plus(x, k, rng):
    centers = [x[rng.integers(len(x))].copy()]
    distances = np.sum((x - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        total = distances.sum()
        if total <= 0:
            raise ValueError("Fewer distinct observations than requested clusters")
        index = min(np.searchsorted(np.cumsum(distances), rng.random() * total), len(x)-1)
        centers.append(x[index].copy())
        distances = np.minimum(distances, np.sum((x - centers[-1]) ** 2, axis=1))
    return np.asarray(centers)


def fit_kmeans(x, k, seed=42, n_init=20, max_iter=300, tol=1e-4):
    """Lloyd updates, k-means++ starts, best SSE of n_init starts.

    Stop on identical assignments or total squared center shift <=
    tol * mean feature variance. Empty clusters move to farthest observations.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or k < 2 or k >= len(x):
        raise ValueError("Invalid k-means input")
    rng = np.random.default_rng(seed)
    tolerance = tol * np.var(x, axis=0).mean()
    best = None
    converged_runs = 0
    for run in range(n_init):
        centers = _kmeans_plus_plus(x, k, rng)
        previous = None
        converged = False
        for iteration in range(1, max_iter + 1):
            labels, distances = vq(x, centers, check_finite=False)
            counts = np.bincount(labels, minlength=k)
            new = np.empty_like(centers)
            for j in range(x.shape[1]):
                new[:, j] = np.bincount(labels, weights=x[:, j], minlength=k) / np.maximum(counts, 1)
            empty = np.flatnonzero(counts == 0)
            if len(empty):
                farthest = np.argsort(distances, kind="stable")[::-1][:len(empty)]
                new[empty] = x[farthest]
            shift = np.sum((new - centers) ** 2)
            identical = previous is not None and np.array_equal(labels, previous)
            centers = new
            if not len(empty) and (identical or shift <= tolerance):
                converged = True
                break
            previous = labels.copy()
        labels, distances = vq(x, centers, check_finite=False)
        inertia = float(distances @ distances)
        converged_runs += int(converged)
        if best is None or inertia < best["inertia"]:
            best = {"centers": centers.copy(), "labels": labels.copy(), "inertia": inertia,
                    "iterations": iteration, "converged": converged, "best_initialization": run}
    best["converged_initializations"] = converged_runs
    best["n_init"] = n_init
    return best


def predict_kmeans(x, centers):
    return vq(np.ascontiguousarray(x, dtype=float), centers, check_finite=True)[0]


def adjusted_rand(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) != len(b):
        raise ValueError("Assignments have different lengths")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max()+1, bi.max()+1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    choose2 = lambda z: np.sum(z * (z-1) / 2)
    total = len(a) * (len(a)-1) / 2
    if total == 0:
        return 1.0
    pairs = choose2(table)
    row, col = choose2(table.sum(1)), choose2(table.sum(0))
    expected, maximum = row * col / total, (row + col) / 2
    return float((pairs-expected)/(maximum-expected)) if maximum != expected else 1.0


def silhouette(x, labels, block_size=256):
    """Mean Euclidean silhouette for exactly the supplied sample."""
    x, labels = np.asarray(x), np.asarray(labels)
    groups, labels = np.unique(labels, return_inverse=True)
    k = len(groups)
    if k < 2 or k >= len(x):
        return None
    counts = np.bincount(labels)
    scores = np.empty(len(x))
    for start in range(0, len(x), block_size):
        stop = min(start+block_size, len(x))
        dist = cdist(x[start:stop], x, metric="euclidean")
        means = np.column_stack([dist[:, labels == j].sum(1) / counts[j] for j in range(k)])
        own = labels[start:stop]
        rows = np.arange(stop-start)
        a = means[rows, own] * counts[own] / np.maximum(counts[own]-1, 1)
        means[rows, own] = np.inf
        b = means.min(1)
        score = (b-a) / np.maximum(np.maximum(a, b), np.finfo(float).eps)
        score[counts[own] == 1] = 0
        scores[start:stop] = score
    return float(scores.mean())
