"""K-Means importé depuis scikit-learn (version de référence)."""

from sklearn.cluster import KMeans


def run_sklearn_kmeans(X, k, random_state=42):
    model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = model.fit_predict(X)
    return model.cluster_centers_, labels, model.inertia_
