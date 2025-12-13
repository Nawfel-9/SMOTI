"""
Classes de noeuds pour l'arbre SMOTI.

Trois types de noeuds:
- RegressionNode: régression linéaire simple sur une variable
- SplitNode: partitionnement des données selon une condition
- LeafNode: feuille avec valeur de prédiction constante
"""

import numpy as np


class RegressionNode:
    """
    Noeud de régression linéaire simple.
    
    Effectue: y = intercept + slope * X[feature_index]
    La prédiction est ajoutée à la prédiction accumulée le long du chemin.
    """
    
    def __init__(self, feature_index, slope, intercept, n_samples=0, depth=0, transformations=None):
        self.feature_index = feature_index
        self.slope = slope
        self.intercept = intercept
        self.n_samples = n_samples
        self.depth = depth
        self.transformations = transformations if transformations is not None else {}
        self.child = None  # Un seul enfant
    
    def predict(self, X, accumulated):
        """Ajoute la contribution de ce noeud et passe à l'enfant."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Contribution: intercept + slope * x_j
        contribution = self.intercept + self.slope * X[:, self.feature_index]
        new_accumulated = accumulated + contribution
        
        if self.child is not None:
            # Transform X for the child
            X_child = X.copy()
            for feat_idx, params in self.transformations.items():
                # x_target_new = x_target - (intercept + slope * x_reg)
                prediction = params["intercept"] + params["slope"] * X[:, self.feature_index]
                X_child[:, feat_idx] = X[:, feat_idx] - prediction
            
            return self.child.predict(X_child, new_accumulated)
        return new_accumulated
    
    def __str__(self):
        return f"Regression(X[{self.feature_index}]): y += {self.intercept:.3f} + {self.slope:.3f} * x"


class SplitNode:
    """
    Noeud de partitionnement (split).
    
    Pour variables continues: X[feature_index] <= threshold
    Pour variables catégorielles: X[feature_index] in categories_left
    """
    
    def __init__(self, feature_index, threshold=None, categories_left=None, 
                 is_categorical=False, n_samples=0, depth=0):
        self.feature_index = feature_index
        self.threshold = threshold
        self.categories_left = categories_left if categories_left else set()
        self.is_categorical = is_categorical
        self.n_samples = n_samples
        self.depth = depth
        self.left_child = None
        self.right_child = None
    
    def predict(self, X, accumulated):
        """Route les échantillons vers le bon enfant."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        n = X.shape[0]
        predictions = np.zeros(n)
        
        # Déterminer qui va à gauche
        if self.is_categorical:
            go_left = np.array([X[i, self.feature_index] in self.categories_left 
                               for i in range(n)])
        else:
            go_left = X[:, self.feature_index] <= self.threshold
        
        go_right = ~go_left
        
        # Prédictions pour chaque branche
        if np.any(go_left) and self.left_child:
            predictions[go_left] = self.left_child.predict(X[go_left], accumulated[go_left])
        
        if np.any(go_right) and self.right_child:
            predictions[go_right] = self.right_child.predict(X[go_right], accumulated[go_right])
        
        return predictions
    
    def __str__(self):
        if self.is_categorical:
            return f"Split(X[{self.feature_index}] in {self.categories_left})"
        return f"Split(X[{self.feature_index}] <= {self.threshold:.3f})"


class LeafNode:
    """
    Noeud feuille.
    
    Contient une valeur de prédiction constante (moyenne des résidus).
    La prédiction finale = accumulated + prediction_value
    """
    
    def __init__(self, prediction_value, n_samples=0, depth=0):
        self.prediction_value = prediction_value
        self.n_samples = n_samples
        self.depth = depth
    
    def predict(self, X, accumulated):
        """Retourne la prédiction finale."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return accumulated + self.prediction_value
    
    def __str__(self):
        return f"Leaf(y = {self.prediction_value:.3f})"


# === Fonctions utilitaires pour l'arbre ===

def count_nodes(node):
    """Compte les noeuds par type."""
    counts = {"regression": 0, "split": 0, "leaf": 0, "total": 0}
    
    def _count(n):
        if n is None:
            return
        counts["total"] += 1
        
        if isinstance(n, RegressionNode):
            counts["regression"] += 1
            _count(n.child)
        elif isinstance(n, SplitNode):
            counts["split"] += 1
            _count(n.left_child)
            _count(n.right_child)
        elif isinstance(n, LeafNode):
            counts["leaf"] += 1
    
    _count(node)
    return counts


def get_tree_depth(node):
    """Calcule la profondeur de l'arbre."""
    if node is None:
        return 0
    
    if isinstance(node, LeafNode):
        return 1
    elif isinstance(node, RegressionNode):
        return 1 + get_tree_depth(node.child)
    elif isinstance(node, SplitNode):
        return 1 + max(get_tree_depth(node.left_child), 
                       get_tree_depth(node.right_child))
    return 0


def print_tree(node, indent=""):
    """Affiche l'arbre de manière récursive."""
    if node is None:
        print(f"{indent}(vide)")
        return
    
    print(f"{indent}{node} [n={node.n_samples}]")
    
    if isinstance(node, RegressionNode):
        print_tree(node.child, indent + "  └─ ")
    elif isinstance(node, SplitNode):
        print(f"{indent}  ├─ [Gauche]:")
        print_tree(node.left_child, indent + "  │  ")
        print(f"{indent}  └─ [Droite]:")
        print_tree(node.right_child, indent + "     ")
