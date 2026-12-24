"""Construction de l'arbre SMOTI."""

import numpy as np

from .node import LeafNode, RegressionNode, SplitNode, depth, print_tree, walk
from .utils import best_categories, best_threshold, find_categorical, fit_line


class SMOTITreeRegressor:
    """
    Arbre de régression avec deux types de noeuds internes: des droites et des partages.

    Paramètres:
    -----------
    max_depth : int
        Profondeur maximale de l'arbre
    min_samples_leaf : int
        Nombre minimal de lignes de chaque côté d'un partage
    min_samples_split : int
        Nombre minimal de lignes pour ajouter un noeud
    min_improvement : float
        Gain minimal (après pondération par alpha) pour ajouter un noeud
    alpha : float (0 à 1)
        Préférence entre les droites (1) et les partages (0)
    categorical_features : list
        Indices des variables catégorielles. Les variables entières avec au plus
        10 valeurs différentes sont aussi traitées comme catégorielles.
    """

    def __init__(self, max_depth=10, min_samples_leaf=5, min_samples_split=10,
                 min_improvement=0.01, alpha=0.5, categorical_features=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.min_improvement = min_improvement
        self.alpha = alpha
        self.categorical_features = categorical_features
        self.root_ = None

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("Les données contiennent des valeurs manquantes ou infinies.")
        self.n_features_ = X.shape[1]
        self.categorical_features_ = sorted({*(self.categorical_features or []), *find_categorical(X)})
        self.continuous_features_ = [j for j in range(X.shape[1]) if j not in self.categorical_features_]
        self.root_ = self._build(X, y, level=0)

        kinds = [type(node) for node in walk(self.root_)]
        self.n_nodes_ = {"regression": kinds.count(RegressionNode), "split": kinds.count(SplitNode),
                         "leaf": kinds.count(LeafNode), "total": len(kinds)}
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.root_.predict(X, np.zeros(len(X)))

    def score(self, X, y):
        """Coefficient de détermination R²."""
        y = np.asarray(y, dtype=float)
        total = np.sum((y - y.mean()) ** 2)
        return 1 - np.sum((y - self.predict(X)) ** 2) / total if total > 1e-10 else 0.0

    def _build(self, X, y, level):
        """Choisit la meilleure droite ou le meilleur partage, puis continue avec les enfants."""
        n = len(y)
        leaf = LeafNode(float(y.mean()), n)
        if level >= self.max_depth or n < max(2, self.min_samples_split, 2 * self.min_samples_leaf):
            return leaf
        variance = y.var(ddof=1)
        if variance < 1e-10:
            return leaf

        # Les deux gains sont des parts de la variance, pour pouvoir les comparer
        line_gain, line = self._best_line(X, y)
        split_gain, split = self._best_split(X, y)
        line_gain *= self.alpha / (variance * n)
        split_gain *= (1 - self.alpha) / variance
        if max(line_gain, split_gain) < self.min_improvement:
            return leaf

        if line and line_gain >= split_gain:
            residuals = y - (line.intercept + line.slope * X[:, line.feature_index])
            line.child = self._build(line.transform(X), residuals, level + 1)
            return line
        if split:
            left = split.goes_left(X)
            split.left_child = self._build(X[left], y[left], level + 1)
            split.right_child = self._build(X[~left], y[~left], level + 1)
            return split
        return leaf

    def _best_line(self, X, y):
        """Droite qui réduit le plus la somme des carrés. Retourne (réduction, noeud)."""
        lines = []
        for j in self.continuous_features_:
            intercept, slope = fit_line(X[:, j], y)
            error = np.sum((y - (intercept + slope * X[:, j])) ** 2)
            lines.append((np.sum((y - y.mean()) ** 2) - error, j, intercept, slope))
        if not lines:
            return 0.0, None
        gain, j, intercept, slope = max(lines, key=lambda line: line[0])

        # Droites qui retirent la variable j des autres variables continues
        others = [k for k in self.continuous_features_ if k != j]
        x_intercepts, x_slopes = np.zeros(X.shape[1]), np.zeros(X.shape[1])
        x_intercepts[others], x_slopes[others] = fit_line(X[:, j], X[:, others])
        return gain, RegressionNode(j, intercept, slope, x_intercepts, x_slopes, len(y))

    def _best_split(self, X, y):
        """Partage qui réduit le plus la variance. Retourne (réduction, noeud)."""
        best, node = 0.0, None
        for j in range(X.shape[1]):
            if j in self.categorical_features_:
                threshold = None
                categories, gain = best_categories(X[:, j], y, self.min_samples_leaf)
            else:
                categories = []
                threshold, gain = best_threshold(X[:, j], y, self.min_samples_leaf)
            if gain > best + 1e-12:  # à gain égal, la première variable
                best, node = gain, SplitNode(j, threshold, categories, len(y))
        return best, node

    def get_depth(self):
        return depth(self.root_)

    def get_n_leaves(self):
        return self.n_nodes_["leaf"]

    def get_n_nodes(self):
        """Nombre de noeuds de chaque type."""
        return self.n_nodes_.copy()

    def get_feature_importances(self):
        """Part des lignes qui passent par les noeuds de chaque variable."""
        importances = np.zeros(self.n_features_)
        for node in walk(self.root_):
            if not isinstance(node, LeafNode):
                importances[node.feature_index] += node.n_samples
        return importances / max(importances.sum(), 1)

    def print_tree(self):
        print_tree(self.root_)
