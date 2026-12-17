"""Méthode du coude : tracer l'inertie en fonction de K pour choisir K."""

import matplotlib.pyplot as plt

from kmeans import KMeansScratch


def compute_inertias(X, k_max=10, random_state=0):
    return [KMeansScratch(k, random_state=random_state).fit(X).inertia for k in range(1, k_max + 1)]


def plot_elbow(inertias, ax=None):
    ax = ax or plt.gca()
    ks = range(1, len(inertias) + 1)
    ax.plot(ks, inertias, "o-")
    ax.set_xlabel("K (nombre de clusters)")
    ax.set_ylabel("Inertie")
    ax.set_title("Méthode du coude")
    ax.set_xticks(list(ks))
    return ax
