# kmeans_implementation

Implémentation de K-Means from scratch (NumPy) comparée à scikit-learn, avec la méthode du coude.

- `kmeans.py` : classe `KMeansScratch` (Lloyd + init K-Means++ + n_init)
- `sklearn_kmeans.py` : version de référence scikit-learn
- `elbow.py` : méthode du coude
- `main.py` : génère les données, compare les deux versions, trace les résultats

## Installation

Avec [uv](https://docs.astral.sh/uv/) :

```bash
uv sync              # crée .venv et installe les dépendances (uv.lock)
uv run python main.py
```

Ou avec [devenv](https://devenv.sh/) (Nix) :

```bash
devenv shell         # environnement Python + uv sync automatique
python main.py
devenv up            # lance Jupyter Lab
```

Ajouter une dépendance : `uv add <paquet>`.
