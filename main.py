"""Compare notre K-Means avec celui de scikit-learn et trace la méthode du coude."""

import time

import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from elbow import compute_inertias, plot_elbow
from kmeans import KMeansScratch
from sklearn_kmeans import run_sklearn_kmeans

K = 4

# 1. Données
X, y_true = make_blobs(n_samples=300, centers=K, cluster_std=0.6, random_state=42)

# 2. Notre implémentation
t0 = time.perf_counter()
ours = KMeansScratch(K, random_state=42).fit(X)
t_ours = time.perf_counter() - t0

# 3. scikit-learn
t0 = time.perf_counter()
sk_centroids, sk_labels, sk_inertia = run_sklearn_kmeans(X, K)
t_sk = time.perf_counter() - t0

# 4. Comparaison
print(f"Inertie  (scratch) : {ours.inertia:.3f}   [{ours.n_iter} itérations, {t_ours*1000:.1f} ms]")
print(f"Inertie  (sklearn) : {sk_inertia:.3f}   [{t_sk*1000:.1f} ms]")
print(f"ARI scratch vs sklearn     : {adjusted_rand_score(sk_labels, ours.labels):.3f}")
print(f"ARI scratch vs vrais labels: {adjusted_rand_score(y_true, ours.labels):.3f}")

# 5. Méthode du coude
inertias = compute_inertias(X, k_max=10)

# 6. Affichage
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].scatter(X[:, 0], X[:, 1], c=ours.labels, s=15)
axes[0].scatter(*ours.centroids.T, c="red", marker="x", s=150)
axes[0].set_title("K-Means (scratch)")
axes[1].scatter(X[:, 0], X[:, 1], c=sk_labels, s=15)
axes[1].scatter(*sk_centroids.T, c="red", marker="x", s=150)
axes[1].set_title("K-Means (scikit-learn)")
plot_elbow(inertias, ax=axes[2])
plt.tight_layout()
plt.savefig("resultats.png", dpi=120)
print("Figure enregistrée dans resultats.png")
plt.show()
