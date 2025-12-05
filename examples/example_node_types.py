"""
Exemple illustrant la différence entre les noeuds de régression et de split.

Ce script montre comment SMOTI utilise différemment les noeuds de régression
et les noeuds de split selon la nature des données.
"""

import numpy as np
import sys
import os

# Ajouter le chemin parent pour pouvoir importer smoti
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smoti import SMOTITreeRegressor


def create_purely_linear_data(n_samples=300, seed=42):
    """Crée des données purement linéaires - SMOTI devrait préférer les régressions."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, 3)
    y = 2 * X[:, 0] + 3 * X[:, 1] - 1.5 * X[:, 2] + np.random.randn(n_samples) * 0.2
    return X, y, "Données purement linéaires"


def create_purely_nonlinear_data(n_samples=300, seed=42):
    """Crée des données avec des discontinuités - SMOTI devrait préférer les splits."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, 3)
    
    # Pas de tendance linéaire, seulement des sauts
    y = np.zeros(n_samples)
    y[X[:, 0] > 0] += 5
    y[X[:, 1] > 0.5] += 3
    y[(X[:, 0] < 0) & (X[:, 2] > 0)] -= 2
    y += np.random.randn(n_samples) * 0.3
    
    return X, y, "Données avec discontinuités"


def create_mixed_data(n_samples=300, seed=42):
    """Crée des données mixtes - SMOTI devrait utiliser les deux types de noeuds."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, 3)
    
    # Tendance linéaire globale
    y = 2 * X[:, 0]
    
    # Plus un effet de split
    y += np.where(X[:, 1] > 0, 4, 0)
    
    # Plus une autre tendance linéaire conditionnelle
    y += X[:, 2] * np.where(X[:, 1] > 0, 1, -1)
    
    y += np.random.randn(n_samples) * 0.3
    
    return X, y, "Données mixtes (linéaire + discontinuités)"


def analyze_tree_structure(model, name):
    """Analyse et affiche la structure de l'arbre."""
    print(f"\n{'='*50}")
    print(f"Analyse: {name}")
    print('='*50)
    
    counts = model.get_n_nodes()
    total_internal = counts['regression'] + counts['split']
    
    print(f"\nStructure de l'arbre:")
    print(f"  - Profondeur: {model.get_depth()}")
    print(f"  - Noeuds de régression: {counts['regression']}")
    print(f"  - Noeuds de split: {counts['split']}")
    print(f"  - Feuilles: {counts['leaf']}")
    
    if total_internal > 0:
        pct_reg = 100 * counts['regression'] / total_internal
        pct_split = 100 * counts['split'] / total_internal
        print(f"\nRépartition des noeuds internes:")
        print(f"  - Régression: {pct_reg:.1f}%")
        print(f"  - Split: {pct_split:.1f}%")
    
    print("\nArbre:")
    model.print_tree()


def main():
    print("=" * 70)
    print("SMOTI - Illustration des Types de Noeuds")
    print("=" * 70)
    print("\nCe script montre comment SMOTI choisit entre noeuds de régression")
    print("et noeuds de split selon la nature des données.")
    
    # Configuration commune
    common_params = {
        'max_depth': 4,
        'min_samples_leaf': 10,
        'alpha': 0.5,  # Équilibre entre régression et split
        'min_improvement': 0.01
    }
    
    # Test 1: Données linéaires
    print("\n" + "=" * 70)
    print("TEST 1: Données purement linéaires")
    print("Attendu: SMOTI devrait préférer les noeuds de régression")
    print("=" * 70)
    
    X, y, desc = create_purely_linear_data()
    model = SMOTITreeRegressor(**common_params)
    model.fit(X, y)
    
    r2 = model.score(X, y)
    print(f"\nR² Score: {r2:.4f}")
    analyze_tree_structure(model, desc)
    
    # Test 2: Données non-linéaires
    print("\n" + "=" * 70)
    print("TEST 2: Données avec discontinuités")
    print("Attendu: SMOTI devrait préférer les noeuds de split")
    print("=" * 70)
    
    X, y, desc = create_purely_nonlinear_data()
    model = SMOTITreeRegressor(**common_params)
    model.fit(X, y)
    
    r2 = model.score(X, y)
    print(f"\nR² Score: {r2:.4f}")
    analyze_tree_structure(model, desc)
    
    # Test 3: Données mixtes
    print("\n" + "=" * 70)
    print("TEST 3: Données mixtes")
    print("Attendu: SMOTI devrait utiliser les deux types de noeuds")
    print("=" * 70)
    
    X, y, desc = create_mixed_data()
    model = SMOTITreeRegressor(**common_params)
    model.fit(X, y)
    
    r2 = model.score(X, y)
    print(f"\nR² Score: {r2:.4f}")
    analyze_tree_structure(model, desc)
    
    # Test de l'effet du paramètre alpha
    print("\n" + "=" * 70)
    print("BONUS: Effet du paramètre alpha sur données mixtes")
    print("=" * 70)
    
    X, y, _ = create_mixed_data()
    
    for alpha in [0.2, 0.5, 0.8]:
        model = SMOTITreeRegressor(
            max_depth=4, min_samples_leaf=10, 
            alpha=alpha, min_improvement=0.01
        )
        model.fit(X, y)
        
        counts = model.get_n_nodes()
        r2 = model.score(X, y)
        
        print(f"\nAlpha = {alpha}:")
        print(f"  R² = {r2:.4f}")
        print(f"  Régression: {counts['regression']}, Split: {counts['split']}")
    
    print("\n" + "=" * 70)
    print("Fin de la démonstration")
    print("=" * 70)


if __name__ == "__main__":
    main()
