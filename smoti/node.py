"""
Les trois types de noeuds de l'arbre.

predict(X, total) reçoit les lignes qui passent par le noeud et la prédiction
déjà accumulée depuis la racine. Il renvoie la prédiction finale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LeafNode:
    """Feuille: ajoute une constante, la moyenne de ce qui reste à expliquer."""

    prediction_value: float
    n_samples: int
    children: tuple = ()

    def predict(self, X, total):
        return total + self.prediction_value

    def __str__(self):
        return f"Feuille: {self.prediction_value:+.3f}"


@dataclass
class RegressionNode:
    """
    Droite sur une variable: ajoute intercept + slope * x.

    La même variable est aussi retirée des autres (résidualisation), avec une
    droite par variable: x_intercepts et x_slopes. Elles valent 0 pour les
    variables qui ne changent pas.
    """

    feature_index: int
    intercept: float
    slope: float
    x_intercepts: np.ndarray
    x_slopes: np.ndarray
    n_samples: int
    child: object = None

    @property
    def children(self):
        return (self.child,)

    def transform(self, X):
        """Retire des autres variables ce que la variable du noeud explique."""
        return X - (self.x_intercepts + np.outer(X[:, self.feature_index], self.x_slopes))

    def predict(self, X, total):
        line = self.intercept + self.slope * X[:, self.feature_index]
        return self.child.predict(self.transform(X), total + line)

    def __str__(self):
        return f"Droite: {self.intercept:+.3f} {self.slope:+.3f} * X[{self.feature_index}]"


@dataclass
class SplitNode:
    """
    Partage des lignes en deux groupes.

    Variable continue: à gauche si X[feature_index] <= threshold
    Variable catégorielle: à gauche si X[feature_index] est dans categories_left
    """

    feature_index: int
    threshold: float | None
    categories_left: list = field(default_factory=list)
    n_samples: int = 0
    left_child: object = None
    right_child: object = None

    @property
    def children(self):
        return self.left_child, self.right_child

    def goes_left(self, X):
        x = X[:, self.feature_index]
        return np.isin(x, self.categories_left) if self.threshold is None else x <= self.threshold

    def predict(self, X, total):
        left = self.goes_left(X)
        result = np.empty(len(X))
        result[left] = self.left_child.predict(X[left], total[left])
        result[~left] = self.right_child.predict(X[~left], total[~left])
        return result

    def __str__(self):
        if self.threshold is None:
            return f"Partage: X[{self.feature_index}] dans {self.categories_left}"
        return f"Partage: X[{self.feature_index}] <= {self.threshold:.3f}"


def walk(node):
    """Tous les noeuds, de la racine aux feuilles."""
    yield node
    for child in node.children:
        yield from walk(child)


def depth(node):
    return 1 + max(map(depth, node.children), default=0)


def print_tree(node, indent=""):
    print(f"{indent}{node} [n={node.n_samples}]")
    for child in node.children:
        print_tree(child, indent + "|  ")
