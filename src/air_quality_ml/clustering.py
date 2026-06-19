"""K-Means clustering helpers.

Author: HAMAILI Ahmed-Imad
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .config import RANDOM_STATE


@dataclass
class ClusteringResult:
    """Container returned by the clustering pipeline."""

    labels: np.ndarray
    pca_points: np.ndarray
    inertia_by_k: list[float]


def run_kmeans(features_scaled, cluster_count: int = 3, max_k: int = 10) -> ClusteringResult:
    """Run elbow analysis, K-Means clustering and PCA projection."""
    inertia = []
    for k in range(1, max_k + 1):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(features_scaled)
        inertia.append(float(model.inertia_))

    final_model = KMeans(n_clusters=cluster_count, random_state=RANDOM_STATE, n_init=10)
    labels = final_model.fit_predict(features_scaled)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_points = pca.fit_transform(features_scaled)

    return ClusteringResult(labels=labels, pca_points=pca_points, inertia_by_k=inertia)
