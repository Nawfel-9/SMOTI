"""Comparaison avec scikit-learn sur California Housing (prix de maisons, 0,4 Mo à télécharger)."""

import sys
from pathlib import Path

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoti import SMOTITreeRegressor

data = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

smoti = SMOTITreeRegressor(max_depth=8, min_samples_leaf=20)
models = {
    "SMOTI": smoti,
    "SMOTI, plus de droites": SMOTITreeRegressor(max_depth=8, min_samples_leaf=20, alpha=0.8),
    "Arbre de décision": DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42),
    "Régression linéaire": LinearRegression(),
    "Forêt aléatoire": RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    leaves = f"{model.get_n_leaves()} feuilles" if hasattr(model, "get_n_leaves") else ""
    print(f"{name:24} R2 = {model.score(X_test, y_test):.3f}  {leaves}")

print("\nImportance des variables pour SMOTI")
for value, name in sorted(zip(smoti.get_feature_importances(), data.feature_names), reverse=True):
    print(f"{name:12} {value:.2f} {'#' * int(40 * value)}")

print("\nDébut de l'arbre")
SMOTITreeRegressor(max_depth=3, min_samples_leaf=20).fit(X_train, y_train).print_tree()
