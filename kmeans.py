"""Implémentation de K-Means "from scratch" avec NumPy (algorithme de Lloyd).

Complexité :
    - une itération : O(n * k * d)
    - total         : O(n * k * d * i)   (i = nombre d'itérations)
    - mémoire       : O(n * k)           (matrice des distances)
"""

import numpy as np


class KMeansScratch:
    def __init__(self, k, max_iter=300, tol=1e-4, n_init=10, init="k-means++", random_state=None):
        if k < 1:
            raise ValueError("k doit être >= 1")
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.init = init
        self.rng = np.random.default_rng(random_state)

    # ---------- Initialisation ----------
    def _init_random(self, X):
        idx = self.rng.choice(len(X), self.k, replace=False)
        return X[idx].copy()

    def _init_kmeans_pp(self, X):
        """K-Means++ : chaque nouveau centroïde est tiré avec une probabilité ∝ D(x)²."""
        centroids = [X[self.rng.integers(len(X))]]
        for _ in range(1, self.k):
            d2 = np.min(self._sq_distances(X, np.array(centroids)), axis=1)
            total = d2.sum()
            if total == 0:  # tous les points sont déjà des centroïdes
                probs = np.full(len(X), 1 / len(X))
            else:
                probs = d2 / total
            centroids.append(X[self.rng.choice(len(X), p=probs)])
        return np.array(centroids, dtype=float)

    # ---------- Outils ----------
    @staticmethod
    def _sq_distances(X, centroids):
        """Distances euclidiennes au carré, shape (n, k)."""
        return ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)

    def _single_run(self, X):
        centroids = self._init_kmeans_pp(X) if self.init == "k-means++" else self._init_random(X)
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            # Affectation : chaque point va au centroïde le plus proche
            labels = self._sq_distances(X, centroids).argmin(axis=1)

            # Mise à jour : moyenne des points de chaque cluster
            new_centroids = centroids.copy()
            for j in range(self.k):
                members = X[labels == j]
                if len(members) > 0:  # cluster vide -> on garde l'ancien centroïde
                    new_centroids[j] = members.mean(axis=0)

            # Convergence
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            if shift < self.tol:
                break

        labels = self._sq_distances(X, centroids).argmin(axis=1)
        inertia = ((X - centroids[labels]) ** 2).sum()
        return centroids, labels, inertia, n_iter

    # ---------- API publique (style scikit-learn) ----------
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) < self.k:
            raise ValueError("Il faut au moins k points")
        best = None
        for _ in range(self.n_init):
            run = self._single_run(X)
            if best is None or run[2] < best[2]:
                best = run
        self.centroids, self.labels, self.inertia, self.n_iter = best
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self._sq_distances(X, self.centroids).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels
