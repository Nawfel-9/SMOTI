"""Quels noeuds SMOTI choisit-il selon les données ?"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoti import SMOTITreeRegressor

rng = np.random.default_rng(42)
X = rng.normal(size=(300, 3))
noise = rng.normal(size=300) * 0.3

DATA = {
    "Droites": 2 * X[:, 0] + 3 * X[:, 1] - 1.5 * X[:, 2],
    "Sauts": 5.0 * (X[:, 0] > 0) + 3 * (X[:, 1] > 0.5) - 2 * ((X[:, 0] < 0) & (X[:, 2] > 0)),
    "Droites et sauts": 2 * X[:, 0] + 4 * (X[:, 1] > 0) + X[:, 2] * np.where(X[:, 1] > 0, 1, -1),
}

for name, y in DATA.items():
    model = SMOTITreeRegressor(max_depth=4, min_samples_leaf=10).fit(X, y + noise)
    print(f"\n{name}: R2 = {model.score(X, y + noise):.3f}, noeuds: {model.get_n_nodes()}")
    model.print_tree()

print("\nEffet de alpha sur les données avec droites et sauts")
y = DATA["Droites et sauts"] + noise
for alpha in (0.2, 0.5, 0.8):
    model = SMOTITreeRegressor(max_depth=4, min_samples_leaf=10, alpha=alpha).fit(X, y)
    nodes = model.get_n_nodes()
    print(f"alpha = {alpha}: R2 = {model.score(X, y):.3f}, {nodes['regression']} droites, {nodes['split']} partages")
