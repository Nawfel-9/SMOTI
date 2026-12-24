"""Recherche des droites, des seuils et du type des variables."""

import numpy as np


def fit_line(x, targets):
    """
    Droite des moindres carrés: targets = intercept + slope * x

    targets peut avoir plusieurs colonnes, avec une droite pour chacune.
    """
    centred = x - x.mean()
    spread = centred @ centred
    means = targets.mean(axis=0)
    slope = centred @ (targets - means) / spread if spread > 1e-10 else 0 * means
    return means - slope * x.mean(), slope


def best_threshold(x, y, min_samples_leaf):
    """
    Seuil sur x qui réduit le plus la variance de y.

    Tous les seuils sont évalués en une fois. Après le tri, des sommes cumulées
    donnent la variance de chaque côté sans relire les lignes.

    Retourne (seuil, réduction de la variance), ou (None, 0) si aucun n'est possible.
    """
    n = len(y)
    order = np.argsort(x)
    x, y = x[order], y[order] - y.mean()

    left = np.arange(min_samples_leaf, n - min_samples_leaf + 1)  # nombre de lignes à gauche
    left = left[x[left] != x[left - 1]]  # ne pas séparer des valeurs égales
    if not len(left):
        return None, 0.0
    right = n - left

    sums, squares = np.cumsum(y), np.cumsum(y**2)
    sums_left, squares_left = sums[left - 1], squares[left - 1]
    sums_right, squares_right = sums[-1] - sums_left, squares[-1] - squares_left
    variance_left = (squares_left - sums_left**2 / left) / np.maximum(left - 1, 1)
    variance_right = (squares_right - sums_right**2 / right) / np.maximum(right - 1, 1)

    reductions = y.var(ddof=1) - (left * variance_left + right * variance_right) / n
    best = np.argmax(reductions)
    return (x[left[best] - 1] + x[left[best]]) / 2, reductions[best]


def best_categories(x, y, min_samples_leaf):
    """
    Groupe de catégories qui réduit le plus la variance de y.

    Il suffit de trier les catégories par moyenne de y, puis de chercher un seuil
    sur leur rang.

    Retourne (catégories à gauche, réduction), ou (None, 0).
    """
    categories, codes = np.unique(x, return_inverse=True)
    means = np.bincount(codes, weights=y) / np.bincount(codes)
    ranks = np.argsort(np.argsort(means, kind="stable"))
    threshold, reduction = best_threshold(ranks[codes], y, min_samples_leaf)
    if threshold is None:
        return None, 0.0
    return categories[ranks <= threshold].tolist(), reduction


def find_categorical(X, max_categories=10):
    """Variables qui n'ont que des valeurs entières, et peu de valeurs différentes."""
    return [j for j, column in enumerate(X.T)
            if len(np.unique(column)) <= max_categories and np.allclose(column, np.round(column))]
