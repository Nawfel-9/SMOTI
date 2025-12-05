"""
Exemple d'utilisation de SMOTI sur des données synthétiques.

Ce script démontre l'utilisation basique de SMOTITreeRegressor
sur des données générées avec des relations linéaires et non-linéaires.
"""

import numpy as np
import sys
import os

# Ajouter le chemin parent pour pouvoir importer smoti
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smoti import SMOTITreeRegressor


def generate_synthetic_data(n_samples=500, noise_level=0.5, seed=42):
    """
    Génère des données synthétiques avec des relations linéaires et non-linéaires.
    
    y = 2*X0 + 3*X1 + (5 si X2 > 0 sinon 0) + bruit
    """
    np.random.seed(seed)
    
    X = np.random.randn(n_samples, 4)
    
    # Partie linéaire globale
    y = 2 * X[:, 0] + 3 * X[:, 1]
    
    # Partie non-linéaire (discontinuité basée sur X2)
    y += np.where(X[:, 2] > 0, 5, 0)
    
    # Interaction avec X3
    y += 0.5 * X[:, 2] * X[:, 3]
    
    # Ajout de bruit
    y += np.random.randn(n_samples) * noise_level
    
    return X, y


def main():
    print("=" * 60)
    print("SMOTI - Exemple sur Données Synthétiques")
    print("=" * 60)
    
    # Générer les données
    print("\n1. Génération des données synthétiques...")
    X, y = generate_synthetic_data(n_samples=500)
    print(f"   - Nombre d'échantillons: {len(y)}")
    print(f"   - Nombre de features: {X.shape[1]}")
    
    # Diviser en train/test
    n_train = int(0.8 * len(y))
    indices = np.random.permutation(len(y))
    train_idx, test_idx = indices[:n_train], indices[n_train:]
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    print(f"   - Échantillons d'entraînement: {len(y_train)}")
    print(f"   - Échantillons de test: {len(y_test)}")
    
    # Créer et entraîner le modèle SMOTI
    print("\n2. Entraînement du modèle SMOTI...")
    model = SMOTITreeRegressor(
        max_depth=5,
        min_samples_leaf=10,
        min_improvement=0.01,
        alpha=0.5
    )
    
    model.fit(X_train, y_train)
    print("   Entraînement terminé!")
    
    # Évaluation
    print("\n3. Évaluation du modèle...")
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)
    
    mse_train = np.mean((y_train - y_pred_train) ** 2)
    mse_test = np.mean((y_test - y_pred_test) ** 2)
    
    print(f"   R² (train): {r2_train:.4f}")
    print(f"   R² (test):  {r2_test:.4f}")
    print(f"   MSE (train): {mse_train:.4f}")
    print(f"   MSE (test):  {mse_test:.4f}")
    
    # Statistiques de l'arbre
    print("\n4. Structure de l'arbre:")
    print(f"   - Profondeur: {model.get_depth()}")
    print(f"   - Nombre de noeuds: {model.get_n_nodes()}")
    
    # Importance des features
    print("\n5. Importance des variables:")
    importances = model.get_feature_importances()
    feature_names = ['X0', 'X1', 'X2', 'X3']
    for name, imp in sorted(zip(feature_names, importances), 
                            key=lambda x: x[1], reverse=True):
        bar = '#' * int(imp * 40)
        print(f"   {name:15} {imp:.3f} {bar}")
    
    # Afficher la structure de l'arbre
    print("\n6. Visualisation de l'arbre:")
    print("-" * 60)
    model.print_tree()
    
    # Exemple de prédiction
    print("\n7. Exemple de prédiction:")
    sample_idx = 0
    x_sample = X_test[sample_idx:sample_idx+1]
    y_true = y_test[sample_idx]
    y_pred = model.predict(x_sample)[0]
    
    print(f"   Entrée: {x_sample[0]}")
    print(f"   Valeur réelle:  {y_true:.4f}")
    print(f"   Prédiction:     {y_pred:.4f}")
    print(f"   Erreur:         {abs(y_true - y_pred):.4f}")
    
    print("\n" + "=" * 60)
    print("Fin de l'exemple")
    print("=" * 60)


if __name__ == "__main__":
    main()
