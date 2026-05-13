"""Class structure metrics for embedding spaces.

Measures how well the embedding space reflects class organisation:
  - knn_accuracy   : fraction of samples whose nearest neighbour shares the same class
  - silhouette     : balance between intra-class cohesion and inter-class separation [-1, 1]
  - intra_inter_ratio : mean intra-class distance / mean inter-class distance (lower is better)
"""

import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def knn_accuracy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    k: int = 1,
) -> float:
    """Leave-one-out k-NN accuracy in embedding space.

    For each point, finds its k nearest neighbours excluding itself, and
    checks whether the majority label matches the true label.

    Args:
        embeddings: (N, D) array of embeddings.
        labels: (N,) integer class labels.
        k: Number of neighbours.

    Returns:
        Accuracy in [0, 1].
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="brute")
    nn.fit(embeddings)
    # k+1 neighbours: first is always self (distance 0), skip it
    indices = nn.kneighbors(embeddings, return_distance=False)[:, 1:]
    neighbour_labels = labels[indices]           # (N, k)
    # majority vote (for k=1 this is just the single neighbour's label)
    predicted = np.array([
        np.bincount(row).argmax() for row in neighbour_labels
    ])
    return float((predicted == labels).mean())


def silhouette(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette score over all samples.

    Args:
        embeddings: (N, D) array of embeddings.
        labels: (N,) integer class labels.

    Returns:
        Silhouette score in [-1, 1]. Higher is better.
    """
    return float(silhouette_score(embeddings, labels, metric="euclidean"))


def intra_inter_ratio(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Ratio of mean intra-class distance to mean inter-class distance.

    Computed using class centroids for efficiency.

    Args:
        embeddings: (N, D) array of embeddings.
        labels: (N,) integer class labels.

    Returns:
        Ratio > 0. Lower means better class separation.
    """
    classes = np.unique(labels)
    centroids = np.array([embeddings[labels == c].mean(axis=0) for c in classes])

    # Mean intra-class distance: average distance from each point to its centroid
    intra = np.mean([
        np.linalg.norm(embeddings[labels == c] - centroids[i], axis=1).mean()
        for i, c in enumerate(classes)
    ])

    # Mean inter-class distance: average pairwise distance between centroids
    n = len(centroids)
    inter_dists = [
        np.linalg.norm(centroids[i] - centroids[j])
        for i in range(n) for j in range(i + 1, n)
    ]
    inter = np.mean(inter_dists)

    return float(intra / inter)


def compute(embeddings: np.ndarray, labels: np.ndarray) -> dict:
    """Compute all class structure metrics.

    Args:
        embeddings: (N, D) array of embeddings.
        labels: (N,) integer class labels.

    Returns:
        Dict with keys: knn_accuracy, silhouette, intra_inter_ratio.
    """
    return {
        "knn_accuracy":     knn_accuracy(embeddings, labels),
        "silhouette":       silhouette(embeddings, labels),
        "intra_inter_ratio": intra_inter_ratio(embeddings, labels),
    }
