"""
Exemple d'utilisation de SMOTI sur le dataset California Housing.

Ce script démontre l'utilisation de SMOTI sur un dataset réel
et compare les performances avec d'autres méthodes de régression.
"""

import numpy as np
import sys
import os

# Ajouter le chemin parent pour pouvoir importer smoti
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smoti import SMOTITreeRegressor

try:
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("ATTENTION: scikit-learn n'est pas installé. Installez-le avec:")
    print("  pip install scikit-learn")


def evaluate_model(model, X_train, y_train, X_test, y_test, name):
    """Évalue un modèle et retourne les métriques."""
    # Entraînement
    model.fit(X_train, y_train)
    
    # Prédictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Métriques
    metrics = {
        'name': name,
        'r2_train': r2_score(y_train, y_pred_train),
        'r2_test': r2_score(y_test, y_pred_test),
        'mse_test': mean_squared_error(y_test, y_pred_test),
        'mae_test': mean_absolute_error(y_test, y_pred_test)
    }
    
    return metrics


def main():
    if not SKLEARN_AVAILABLE:
        print("Ce script nécessite scikit-learn.")
        return
    
    print("=" * 70)
    print("SMOTI - Exemple sur California Housing Dataset")
    print("=" * 70)
    
    # Charger les données
    print("\n1. Chargement des données...")
    data = fetch_california_housing()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    
    print(f"   - Nombre d'échantillons: {len(y)}")
    print(f"   - Nombre de features: {X.shape[1]}")
    print(f"   - Features: {feature_names}")
    print(f"   - Cible: Prix médian des maisons (en $100,000)")
    
    # Diviser les données
    print("\n2. Division train/test (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   - Train: {len(y_train)} échantillons")
    print(f"   - Test: {len(y_test)} échantillons")
    
    # Standardisation (optionnelle, pour comparaison équitable)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Définir les modèles à comparer
    print("\n3. Définition des modèles...")
    models = [
        (SMOTITreeRegressor(max_depth=8, min_samples_leaf=20, alpha=0.5), 
         "SMOTI (α=0.5)"),
        (SMOTITreeRegressor(max_depth=8, min_samples_leaf=20, alpha=0.8), 
         "SMOTI (α=0.8)"),
        (SMOTITreeRegressor(max_depth=8, min_samples_leaf=20, alpha=0.2), 
         "SMOTI (α=0.2)"),
        (DecisionTreeRegressor(max_depth=8, min_samples_leaf=20), 
         "Decision Tree"),
        (LinearRegression(), 
         "Linear Regression"),
        (Ridge(alpha=1.0), 
         "Ridge Regression"),
        (RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42), 
         "Random Forest"),
        (GradientBoostingRegressor(n_estimators=50, max_depth=4, random_state=42),
         "Gradient Boosting"),
    ]
    
    # Évaluer chaque modèle
    print("\n4. Évaluation des modèles...")
    print("-" * 70)
    print(f"{'Modèle':<25} {'R² Train':>10} {'R² Test':>10} {'MSE Test':>12} {'MAE Test':>10}")
    print("-" * 70)
    
    results = []
    for model, name in models:
        try:
            metrics = evaluate_model(model, X_train, y_train, X_test, y_test, name)
            results.append(metrics)
            print(f"{name:<25} {metrics['r2_train']:>10.4f} {metrics['r2_test']:>10.4f} "
                  f"{metrics['mse_test']:>12.4f} {metrics['mae_test']:>10.4f}")
        except Exception as e:
            print(f"{name:<25} Erreur: {str(e)[:40]}")
    
    print("-" * 70)
    
    # Analyse détaillée du meilleur modèle SMOTI
    print("\n5. Analyse détaillée du modèle SMOTI (α=0.5)...")
    
    smoti_model = SMOTITreeRegressor(
        max_depth=8, 
        min_samples_leaf=20, 
        alpha=0.5,
        min_improvement=0.001
    )
    smoti_model.fit(X_train, y_train)
    
    print(f"\n   Structure de l'arbre:")
    print(f"   - Profondeur: {smoti_model.get_depth()}")
    node_counts = smoti_model.get_n_nodes()
    print(f"   - Noeuds de régression: {node_counts['regression']}")
    print(f"   - Noeuds de split: {node_counts['split']}")
    print(f"   - Feuilles: {node_counts['leaf']}")
    print(f"   - Total: {node_counts['total']}")
    
    # Importance des features
    print(f"\n   Importance des variables:")
    importances = smoti_model.get_feature_importances()
    sorted_features = sorted(zip(feature_names, importances), 
                            key=lambda x: x[1], reverse=True)
    
    for name, imp in sorted_features:
        bar = '#' * int(imp * 40)
        print(f"   {name:15} {imp:.3f} {bar}")
    
    # Afficher un aperçu de l'arbre
    print("\n6. Aperçu de la structure de l'arbre:")
    print("-" * 70)
    smoti_model.print_tree()
    
    # Exemples de prédictions
    print("\n7. Exemples de prédictions:")
    print("-" * 70)
    
    for i in range(min(5, len(y_test))):
        y_true = y_test[i]
        y_pred = smoti_model.predict(X_test[i:i+1])[0]
        error = abs(y_true - y_pred)
        print(f"   Échantillon {i+1}: Réel = {y_true:.3f}, "
              f"Prédit = {y_pred:.3f}, Erreur = {error:.3f}")
    
    # Résumé
    print("\n" + "=" * 70)
    print("RÉSUMÉ")
    print("=" * 70)
    
    # Trouver le meilleur modèle selon R² test
    best_model = max(results, key=lambda x: x['r2_test'])
    print(f"\nMeilleur modèle (R² test): {best_model['name']} "
          f"avec R² = {best_model['r2_test']:.4f}")
    
    # Comparer SMOTI avec Decision Tree
    smoti_result = next((r for r in results if 'SMOTI' in r['name'] and 'α=0.5' in r['name']), None)
    dt_result = next((r for r in results if r['name'] == 'Decision Tree'), None)
    
    if smoti_result and dt_result:
        print(f"\nComparaison SMOTI vs Decision Tree:")
        print(f"   R² Test - SMOTI: {smoti_result['r2_test']:.4f}, "
              f"DT: {dt_result['r2_test']:.4f}")
        diff = smoti_result['r2_test'] - dt_result['r2_test']
        if diff > 0:
            print(f"   → SMOTI est meilleur de {diff:.4f} points de R²")
        else:
            print(f"   → Decision Tree est meilleur de {-diff:.4f} points de R²")
    
    print("\n" + "=" * 70)
    print("Fin de l'exemple")
    print("=" * 70)


if __name__ == "__main__":
    main()
