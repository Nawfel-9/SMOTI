"""
Fonctions utilitaires pour l'algorithme SMOTI.

Contient:
- Régression linéaire simple
- Transformation des données (résidualisation)
- Évaluation des splits
- Détection des types de variables
"""

import numpy as np


# === RÉGRESSION LINÉAIRE ===

def simple_linear_regression(X, y, feature_idx):
    """
    Régression linéaire simple: y = intercept + slope * X[feature_idx]
    
    Retourne: (intercept, slope, r_squared)
    """
    x = X[:, feature_idx]
    
    # Cas dégénérés
    if len(x) < 2 or np.std(x) < 1e-10:
        return float(np.mean(y)), 0.0, 0.0
    
    # Calcul par moindres carrés
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sum((x - x_mean) ** 2)
    
    if abs(denominator) < 1e-10:
        return y_mean, 0.0, 0.0
    
    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    
    # Calcul R²
    y_pred = intercept + slope * x
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 1e-10 else 0.0
    r_squared = max(0.0, min(1.0, r_squared))
    
    return intercept, slope, r_squared


# === MÉTRIQUES ===

def compute_mse(y_true, y_pred):
    """Erreur quadratique moyenne."""
    if len(y_true) == 0:
        return float('inf')
    return float(np.mean((y_true - y_pred) ** 2))


def compute_sse(y_true, y_pred):
    """Somme des erreurs quadratiques."""
    return float(np.sum((y_true - y_pred) ** 2))


def compute_variance(y):
    """Variance de y."""
    if len(y) < 2:
        return 0.0
    return float(np.var(y, ddof=1))


def compute_bic(sse, n_samples, n_parameters):
    """Critère d'information bayésien (BIC)."""
    if n_samples == 0 or sse <= 0:
        return float('inf')
    return n_samples * np.log(sse / n_samples) + n_parameters * np.log(n_samples)


def compute_aic(sse, n_samples, n_parameters):
    """Critère d'information d'Akaike (AIC)."""
    if n_samples == 0 or sse <= 0:
        return float('inf')
    return n_samples * np.log(sse / n_samples) + 2 * n_parameters


def compute_adjusted_r_squared(r_squared, n_samples, n_predictors):
    """R² ajusté."""
    if n_samples <= n_predictors + 1:
        return 0.0
    return 1 - (1 - r_squared) * (n_samples - 1) / (n_samples - n_predictors - 1)


# === RÉSIDUALISATION (transformation des données) ===

def residualize_target(X, y, feature_idx, slope, intercept):
    """
    Calcule les résidus de y après régression.
    
    résidus = y - (intercept + slope * X[feature_idx])
    """
    predictions = intercept + slope * X[:, feature_idx]
    return y - predictions


def residualize_feature(X, reg_feature_idx, target_feature_idx):
    """
    Résidualise une variable par rapport à une autre.
    
    Retire l'effet de X[reg_feature_idx] sur X[target_feature_idx].
    
    Retourne: (residuals, slope, intercept)
    """
    x_reg = X[:, reg_feature_idx]
    x_target = X[:, target_feature_idx]
    
    # Régression de x_target sur x_reg
    intercept, slope, _ = simple_linear_regression(X, x_target, reg_feature_idx)
    
    # Résidus
    predictions = intercept + slope * x_reg
    return x_target - predictions, slope, intercept


def transform_data_after_regression(X, y, reg_feature_idx, slope, intercept, 
                                     continuous_features, categorical_features):
    """
    Transforme les données après un noeud de régression (résidualisation).
    
    Dans SMOTI:
    1. Y est remplacé par ses résidus
    2. Les autres variables continues sont résidués par rapport à X[reg_feature_idx]
    3. Les variables catégorielles restent inchangées
    
    Retourne: (X_transformed, y_transformed, transformations)
    """
    X_transformed = X.copy()
    transformations = {}
    
    # Résidualiser y
    y_transformed = residualize_target(X, y, reg_feature_idx, slope, intercept)
    
    # Résidualiser les autres variables continues
    for feat_idx in continuous_features:
        if feat_idx != reg_feature_idx:
            residuals, s, i = residualize_feature(X, reg_feature_idx, feat_idx)
            X_transformed[:, feat_idx] = residuals
            transformations[feat_idx] = {"slope": s, "intercept": i}
    
    return X_transformed, y_transformed, transformations


# === RECHERCHE DU MEILLEUR SPLIT ===

def find_best_split_continuous(X, y, feature_idx, min_samples_leaf):
    """
    Trouve le meilleur seuil de split pour une variable continue.
    
    Retourne: (threshold, reduction) ou (None, -inf)
    """
    x = X[:, feature_idx]
    n = len(y)
    
    if n < 2 * min_samples_leaf:
        return None, float('-inf')
    
    # Trier les valeurs
    sorted_idx = np.argsort(x)
    x_sorted = x[sorted_idx]
    y_sorted = y[sorted_idx]
    
    var_total = compute_variance(y)
    if var_total < 1e-10:
        return None, float('-inf')
    
    best_threshold = None
    best_reduction = float('-inf')
    
    # Parcourir les seuils possibles
    for i in range(min_samples_leaf, n - min_samples_leaf + 1):
        # Éviter de couper entre valeurs identiques
        if x_sorted[i] == x_sorted[i - 1]:
            continue
        
        threshold = (x_sorted[i - 1] + x_sorted[i]) / 2
        
        y_left = y_sorted[:i]
        y_right = y_sorted[i:]
        
        n_left, n_right = len(y_left), len(y_right)
        
        var_left = compute_variance(y_left) if n_left > 1 else 0
        var_right = compute_variance(y_right) if n_right > 1 else 0
        
        weighted_var = (n_left * var_left + n_right * var_right) / n
        reduction = var_total - weighted_var
        
        if reduction > best_reduction:
            best_reduction = reduction
            best_threshold = threshold
    
    return best_threshold, best_reduction


def find_best_split_categorical(X, y, feature_idx, min_samples_leaf):
    """
    Trouve le meilleur split pour une variable catégorielle.
    
    Retourne: (categories_left, reduction) ou (None, -inf)
    """
    x = X[:, feature_idx]
    n = len(y)
    
    categories = np.unique(x)
    if len(categories) < 2:
        return None, float('-inf')
    
    var_total = compute_variance(y)
    if var_total < 1e-10:
        return None, float('-inf')
    
    # Moyenne et compte par catégorie
    cat_means = {}
    cat_counts = {}
    for cat in categories:
        mask = x == cat
        cat_means[cat] = np.mean(y[mask])
        cat_counts[cat] = np.sum(mask)
    
    # Trier par moyenne
    sorted_cats = sorted(categories, key=lambda c: cat_means[c])
    
    best_categories_left = None
    best_reduction = float('-inf')
    
    # Essayer toutes les partitions
    for i in range(1, len(sorted_cats)):
        cats_left = set(sorted_cats[:i])
        
        n_left = sum(cat_counts[c] for c in cats_left)
        n_right = n - n_left
        
        if n_left < min_samples_leaf or n_right < min_samples_leaf:
            continue
        
        mask_left = np.isin(x, list(cats_left))
        y_left = y[mask_left]
        y_right = y[~mask_left]
        
        var_left = compute_variance(y_left) if len(y_left) > 1 else 0
        var_right = compute_variance(y_right) if len(y_right) > 1 else 0
        
        weighted_var = (n_left * var_left + n_right * var_right) / n
        reduction = var_total - weighted_var
        
        if reduction > best_reduction:
            best_reduction = reduction
            best_categories_left = cats_left
    
    return best_categories_left, best_reduction


# === ÉVALUATION DES NOEUDS ===

def evaluate_regression_node(X, y, feature_idx):
    """
    Évalue un noeud de régression potentiel.
    
    Retourne: (intercept, slope, reduction, r_squared)
    """
    intercept, slope, r_squared = simple_linear_regression(X, y, feature_idx)
    
    # SSE avant (prédiction = moyenne)
    sse_before = compute_sse(y, np.full_like(y, np.mean(y)))
    
    # SSE après régression
    y_pred = intercept + slope * X[:, feature_idx]
    sse_after = compute_sse(y, y_pred)
    
    reduction = sse_before - sse_after
    
    return intercept, slope, reduction, r_squared


def evaluate_split_node(X, y, feature_idx, is_categorical, min_samples_leaf):
    """
    Évalue un noeud de split potentiel.
    
    Retourne un dict avec: feature_idx, threshold, categories_left, reduction, valid
    """
    result = {
        "feature_idx": feature_idx,
        "is_categorical": is_categorical,
        "threshold": None,
        "categories_left": None,
        "reduction": float('-inf'),
        "valid": False
    }
    
    if is_categorical:
        cats_left, reduction = find_best_split_categorical(X, y, feature_idx, min_samples_leaf)
        if cats_left is not None:
            result["categories_left"] = cats_left
            result["reduction"] = reduction
            result["valid"] = True
    else:
        threshold, reduction = find_best_split_continuous(X, y, feature_idx, min_samples_leaf)
        if threshold is not None:
            result["threshold"] = threshold
            result["reduction"] = reduction
            result["valid"] = True
    
    return result


def partition_data(X, y, feature_idx, threshold=None, categories_left=None, is_categorical=False):
    """
    Partitionne les données selon un split.
    
    Retourne: (X_left, y_left, X_right, y_right)
    """
    if is_categorical:
        mask_left = np.isin(X[:, feature_idx], list(categories_left))
    else:
        mask_left = X[:, feature_idx] <= threshold
    
    X_left = X[mask_left]
    y_left = y[mask_left]
    X_right = X[~mask_left]
    y_right = y[~mask_left]
    
    return X_left, y_left, X_right, y_right


# === DÉTECTION DES TYPES DE VARIABLES ===

def detect_feature_types(X, categorical_features=None, max_categories=10):
    """
    Détecte automatiquement les types de variables.
    
    Une variable est catégorielle si:
    - Elle est spécifiée comme telle
    - Elle a peu de valeurs uniques ET valeurs entières
    
    Retourne: (continuous_features, categorical_features)
    """
    n_features = X.shape[1]
    
    if categorical_features is None:
        categorical_features = []
    
    cat_set = set(categorical_features)
    continuous_list = []
    categorical_list = list(categorical_features)
    
    for i in range(n_features):
        if i in cat_set:
            continue
        
        col = X[:, i]
        n_unique = len(np.unique(col))
        is_integer = np.allclose(col, np.round(col))
        
        if n_unique <= max_categories and is_integer:
            categorical_list.append(i)
        else:
            continuous_list.append(i)
    
    return continuous_list, categorical_list
