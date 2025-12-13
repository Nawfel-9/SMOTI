"""
Implémentation de l'algorithme SMOTI (Stepwise Model Tree Induction).

Référence:
    Malerba et al. (2004). Top-down induction of model trees with 
    regression and splitting nodes. IEEE TPAMI, 26(5), 612-625.
"""

import numpy as np

from .node import RegressionNode, SplitNode, LeafNode, count_nodes, get_tree_depth, print_tree
from .utils import (
    compute_variance,
    evaluate_regression_node,
    evaluate_split_node,
    transform_data_after_regression,
    partition_data,
    detect_feature_types
)


class SMOTITreeRegressor:
    """
    Régresseur SMOTI (Stepwise Model Tree Induction).
    
    Construit un arbre avec deux types de noeuds internes:
    - Noeuds de régression: régression linéaire simple + résidualisation
    - Noeuds de split: partitionnement des données
    
    Paramètres:
    -----------
    max_depth : int
        Profondeur maximale de l'arbre
    min_samples_leaf : int
        Minimum d'échantillons par feuille
    min_samples_split : int
        Minimum d'échantillons pour tenter un split
    min_improvement : float
        Amélioration minimale requise pour ajouter un noeud
    alpha : float (0 à 1)
        Pondération régression vs split (1 = préférer régression)
    categorical_features : list
        Indices des variables catégorielles
    """
    
    def __init__(self, max_depth=10, min_samples_leaf=5, min_samples_split=10,
                 min_improvement=0.01, alpha=0.5, categorical_features=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.min_improvement = min_improvement
        self.alpha = alpha
        self.categorical_features = categorical_features
        
        # Attributs définis après fit
        self.root_ = None
        self.n_features_ = None
        self.continuous_features_ = None
        self.categorical_features_ = None
        self.tree_depth_ = None
        self.n_nodes_ = None
    
    def fit(self, X, y):
        """Entraîne le modèle SMOTI sur les données."""
        try:
            X = np.asarray(X, dtype=float)
        except ValueError:
            raise ValueError("Les données doivent être numériques. Veuillez encoder les variables catégorielles.")
            
        y = np.asarray(y, dtype=float)
        
        self.n_features_ = X.shape[1]
        
        # Détecter les types de variables
        self.continuous_features_, self.categorical_features_ = detect_feature_types(
            X, self.categorical_features
        )
        
        # Variables disponibles pour la régression
        available_continuous = set(self.continuous_features_)
        available_categorical = set(self.categorical_features_)
        
        # Construire l'arbre
        self.root_ = self._build_tree(X, y, 0, available_continuous, available_categorical)
        
        # Statistiques
        self.tree_depth_ = get_tree_depth(self.root_)
        self.n_nodes_ = count_nodes(self.root_)
        
        return self
    
    def predict(self, X):
        """Prédit les valeurs pour X."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # La prédiction accumule les contributions des noeuds de régression
        accumulated = np.zeros(X.shape[0])
        return self.root_.predict(X, accumulated)
    
    def score(self, X, y):
        """Calcule le R² score."""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        if ss_tot < 1e-10:
            return 0.0
        return 1 - (ss_res / ss_tot)
    
    def _build_tree(self, X, y, depth, available_continuous, available_categorical):
        """
        Construit l'arbre récursivement.
        
        À chaque noeud, on décide entre:
        1. Créer une feuille (critères d'arrêt)
        2. Ajouter un noeud de régression
        3. Ajouter un noeud de split
        """
        n = len(y)
        
        # Critères d'arrêt
        if self._should_stop(n, depth, y, available_continuous, available_categorical):
            return LeafNode(float(np.mean(y)), n, depth)
        
        # Évaluer les options
        best_reg = self._find_best_regression(X, y, available_continuous)
        best_split = self._find_best_split(X, y, available_continuous | available_categorical)
        
        # Calculer les scores normalisés
        var_y = compute_variance(y)
        if var_y < 1e-10:
            return LeafNode(float(np.mean(y)), n, depth)
        
        reg_score = best_reg["reduction"] / (var_y * n) if best_reg["valid"] else 0
        split_score = best_split["reduction"] / var_y if best_split["valid"] else 0
        
        # Pondérer par alpha
        weighted_reg = self.alpha * reg_score
        weighted_split = (1 - self.alpha) * split_score
        
        # Vérifier amélioration minimale
        if max(weighted_reg, weighted_split) < self.min_improvement:
            return LeafNode(float(np.mean(y)), n, depth)
        
        # Choisir entre régression et split
        if weighted_reg >= weighted_split and best_reg["valid"]:
            return self._create_regression_node(X, y, depth, n, best_reg,
                                                 available_continuous, available_categorical)
        elif best_split["valid"]:
            return self._create_split_node(X, y, depth, n, best_split,
                                           available_continuous, available_categorical)
        else:
            return LeafNode(float(np.mean(y)), n, depth)
    
    def _should_stop(self, n, depth, y, avail_cont, avail_cat):
        """Vérifie les critères d'arrêt."""
        if depth >= self.max_depth:
            return True
        if n < self.min_samples_split:
            return True
        if n < 2 * self.min_samples_leaf:
            return True
        if len(avail_cont) == 0 and len(avail_cat) == 0:
            return True
        if compute_variance(y) < 1e-10:
            return True
        return False
    
    def _find_best_regression(self, X, y, available):
        """Trouve la meilleure variable pour un noeud de régression."""
        best = {
            "feature_idx": None,
            "intercept": 0.0,
            "slope": 0.0,
            "reduction": float('-inf'),
            "valid": False
        }
        
        for feat_idx in available:
            intercept, slope, reduction, _ = evaluate_regression_node(X, y, feat_idx)
            
            if reduction > best["reduction"]:
                best["feature_idx"] = feat_idx
                best["intercept"] = intercept
                best["slope"] = slope
                best["reduction"] = reduction
                best["valid"] = True
        
        return best
    
    def _find_best_split(self, X, y, available):
        """Trouve la meilleure variable et seuil pour un split."""
        best = {
            "feature_idx": None,
            "threshold": None,
            "categories_left": None,
            "is_categorical": False,
            "reduction": float('-inf'),
            "valid": False
        }
        
        for feat_idx in available:
            is_cat = feat_idx in self.categorical_features_
            result = evaluate_split_node(X, y, feat_idx, is_cat, self.min_samples_leaf)
            
            if result["valid"] and result["reduction"] > best["reduction"]:
                best["feature_idx"] = feat_idx
                best["threshold"] = result["threshold"]
                best["categories_left"] = result["categories_left"]
                best["is_categorical"] = is_cat
                best["reduction"] = result["reduction"]
                best["valid"] = True
        
        return best
    
    def _create_regression_node(self, X, y, depth, n, reg_info, avail_cont, avail_cat):
        """Crée un noeud de régression et continue récursivement."""
        feat_idx = reg_info["feature_idx"]
        slope = reg_info["slope"]
        intercept = reg_info["intercept"]
        
        # Résidualiser les données (transformation SMOTI)
        # Note: On garde la variable dans new_avail_cont pour permettre des splits futurs sur cette variable
        new_avail_cont = avail_cont.copy()
        X_trans, y_trans, transformations = transform_data_after_regression(
            X, y, feat_idx, slope, intercept,
            list(new_avail_cont), list(avail_cat)
        )
        
        # Créer le noeud
        node = RegressionNode(feat_idx, slope, intercept, n, depth, transformations)
        
        # Construire l'enfant
        node.child = self._build_tree(X_trans, y_trans, depth + 1, new_avail_cont, avail_cat)
        
        return node
    
    def _create_split_node(self, X, y, depth, n, split_info, avail_cont, avail_cat):
        """Crée un noeud de split et continue récursivement."""
        feat_idx = split_info["feature_idx"]
        is_cat = split_info["is_categorical"]
        
        # Créer le noeud
        node = SplitNode(
            feat_idx,
            threshold=split_info["threshold"],
            categories_left=split_info["categories_left"],
            is_categorical=is_cat,
            n_samples=n,
            depth=depth
        )
        
        # Partitionner les données
        X_left, y_left, X_right, y_right = partition_data(
            X, y, feat_idx,
            threshold=split_info["threshold"],
            categories_left=split_info["categories_left"],
            is_categorical=is_cat
        )
        
        # Les variables restent disponibles après un split
        node.left_child = self._build_tree(X_left, y_left, depth + 1, 
                                           avail_cont.copy(), avail_cat.copy())
        node.right_child = self._build_tree(X_right, y_right, depth + 1,
                                            avail_cont.copy(), avail_cat.copy())
        
        return node
    
    # === Méthodes utilitaires ===
    
    def get_depth(self):
        """Retourne la profondeur de l'arbre."""
        return self.tree_depth_
    
    def get_n_leaves(self):
        """Retourne le nombre de feuilles."""
        return self.n_nodes_["leaf"]
    
    def get_n_nodes(self):
        """Retourne le compte des noeuds par type."""
        return self.n_nodes_.copy()
    
    def print_tree(self):
        """Affiche la structure de l'arbre."""
        print_tree(self.root_)
    
    def get_feature_importances(self):
        """Calcule l'importance des variables."""
        importances = np.zeros(self.n_features_)
        
        def accumulate(node):
            if node is None:
                return
            if isinstance(node, RegressionNode):
                importances[node.feature_index] += node.n_samples
                accumulate(node.child)
            elif isinstance(node, SplitNode):
                importances[node.feature_index] += node.n_samples
                accumulate(node.left_child)
                accumulate(node.right_child)
        
        accumulate(self.root_)
        
        # Normaliser
        total = np.sum(importances)
        if total > 0:
            importances /= total
        
        return importances
    
    def __repr__(self):
        if self.root_ is not None:
            return (f"SMOTITreeRegressor(depth={self.tree_depth_}, "
                    f"leaves={self.n_nodes_['leaf']})")
        return "SMOTITreeRegressor(not fitted)"
