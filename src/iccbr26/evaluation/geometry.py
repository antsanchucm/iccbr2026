"""Global geometry metrics for embedding spaces.

  - participation_ratio  : how evenly the dimensions are used [1, D]
  - intrinsic_dim        : number of PCA dims needed to explain 90% of variance
  - distance_concentration : coefficient of variation of pairwise distances
  - hubness              : skewness of the k-NN occurrence distribution
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.stats import skew


def participation_ratio(embeddings: np.ndarray) -> float:
    """Participation ratio of the embedding covariance eigenvalues.

    PR = (Σλᵢ)² / Σλᵢ²

    A value of 1 means only one dimension is used; D means all dimensions
    are used equally. Normalised to [0, 1] by dividing by D.

    Args:
        embeddings: (N, D) array of embeddings.

    Returns:
        PR / D in (0, 1]. Higher means more isotropic.
    """
    cov = np.cov(embeddings, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = eigenvalues[eigenvalues > 0]
    pr = eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum()
    return float(pr / embeddings.shape[1])


def intrinsic_dim(embeddings: np.ndarray, variance_threshold: float = 0.90) -> int:
    """Number of PCA components needed to explain a given fraction of variance.

    Args:
        embeddings: (N, D) array of embeddings.
        variance_threshold: Target cumulative explained variance (default 0.90).

    Returns:
        Minimum number of components k such that Σ(k) explained variance ≥ threshold.
    """
    pca = PCA().fit(embeddings)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.searchsorted(cumvar, variance_threshold)) + 1
    return min(k, embeddings.shape[1])


def distance_concentration(embeddings: np.ndarray, n_samples: int = 2000) -> float:
    """Coefficient of variation of pairwise distances.

    In high dimensions, distances tend to concentrate around their mean
    (CV → 0), making nearest-neighbour retrieval less meaningful.

    Args:
        embeddings: (N, D) array of embeddings.
        n_samples: Number of points to subsample for efficiency.

    Returns:
        CV = std / mean of pairwise distances. Lower means more concentrated.
    """
    rng = np.random.default_rng(42)
    idx = rng.choice(len(embeddings), size=min(n_samples, len(embeddings)), replace=False)
    subset = embeddings[idx]
    # Compute upper-triangle pairwise distances
    diff = subset[:, np.newaxis, :] - subset[np.newaxis, :, :]
    dists = np.sqrt((diff ** 2).sum(axis=-1))
    upper = dists[np.triu_indices(len(subset), k=1)]
    return float(upper.std() / upper.mean())


def hubness(embeddings: np.ndarray, k: int = 5) -> float:
    """Skewness of the k-NN occurrence distribution.

    N_k(x) = number of times point x appears in another point's k-NN list.
    A right-skewed distribution (skewness > 0) indicates hubs — points that
    dominate retrieval results regardless of query.

    Args:
        embeddings: (N, D) array of embeddings.
        k: Neighbourhood size.

    Returns:
        Skewness of the N_k distribution. Values near 0 are ideal.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="brute")
    nn.fit(embeddings)
    indices = nn.kneighbors(embeddings, return_distance=False)[:, 1:]  # exclude self
    counts = np.bincount(indices.ravel(), minlength=len(embeddings))
    return float(skew(counts))


def compute(embeddings: np.ndarray) -> dict:
    """Compute all geometry metrics.

    Args:
        embeddings: (N, D) array of embeddings.

    Returns:
        Dict with keys: participation_ratio, intrinsic_dim,
        distance_concentration, hubness.
    """
    return {
        "participation_ratio":    participation_ratio(embeddings),
        "intrinsic_dim":          intrinsic_dim(embeddings),
        "distance_concentration": distance_concentration(embeddings),
        "hubness":                hubness(embeddings),
    }
