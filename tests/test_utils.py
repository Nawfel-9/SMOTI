"""
Tests spécifiques pour les fonctions utilitaires de SMOTI.
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smoti.utils import (
    simple_linear_regression,
    compute_mse,
    compute_sse,
    compute_variance,
    residualize_target,
    residualize_feature,
    transform_data_after_regression,
    find_best_split_continuous,
    find_best_split_categorical,
    evaluate_regression_node,
    evaluate_split_node,
    partition_data_by_split,
    detect_feature_types,
    compute_bic,
    compute_aic,
    compute_adjusted_r_squared
)


class TestLinearRegression(unittest.TestCase):
    """Tests détaillés pour la régression linéaire simple."""
    
    def test_perfect_positive_correlation(self):
        """Test avec corrélation positive parfaite."""
        X = np.array([[i] for i in range(1, 6)], dtype=float)
        X = np.hstack([X, np.zeros((5, 2))])
        y = np.array([2, 4, 6, 8, 10], dtype=float)
        
        intercept, slope, r2 = simple_linear_regression(X, y, 0)
        
        self.assertAlmostEqual(slope, 2.0, places=5)
        self.assertAlmostEqual(intercept, 0.0, places=5)
        self.assertAlmostEqual(r2, 1.0, places=5)
    
    def test_perfect_negative_correlation(self):
        """Test avec corrélation négative parfaite."""
        X = np.array([[i] for i in range(1, 6)], dtype=float)
        X = np.hstack([X, np.zeros((5, 2))])
        y = np.array([10, 8, 6, 4, 2], dtype=float)
        
        intercept, slope, r2 = simple_linear_regression(X, y, 0)
        
        self.assertAlmostEqual(slope, -2.0, places=5)
        self.assertAlmostEqual(intercept, 12.0, places=5)
        self.assertAlmostEqual(r2, 1.0, places=5)
    
    def test_no_correlation(self):
        """Test sans corrélation (données aléatoires)."""
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = np.random.randn(100)  # Indépendant de X
        
        _, _, r2 = simple_linear_regression(X, y, 0)
        
        # R² devrait être proche de 0
        self.assertLess(abs(r2), 0.1)
    
    def test_constant_x(self):
        """Test avec X constant."""
        X = np.ones((10, 3))
        y = np.random.randn(10)
        
        intercept, slope, r2 = simple_linear_regression(X, y, 0)
        
        # Slope devrait être 0 car pas de variation en X
        self.assertAlmostEqual(slope, 0.0, places=5)
        self.assertAlmostEqual(intercept, np.mean(y), places=5)
    
    def test_two_samples(self):
        """Test avec seulement 2 échantillons."""
        X = np.array([[0], [1]], dtype=float)
        X = np.hstack([X, np.zeros((2, 2))])
        y = np.array([0, 1], dtype=float)
        
        intercept, slope, r2 = simple_linear_regression(X, y, 0)
        
        self.assertAlmostEqual(slope, 1.0, places=5)
        self.assertAlmostEqual(intercept, 0.0, places=5)


class TestResidualisation(unittest.TestCase):
    """Tests pour les fonctions de résidualisation."""
    
    def test_residualize_target_perfect_fit(self):
        """Test de résidualisation avec fit parfait."""
        X = np.array([[1, 0], [2, 0], [3, 0], [4, 0]], dtype=float)
        y = np.array([2, 4, 6, 8], dtype=float)  # y = 2x
        
        residuals = residualize_target(X, y, 0, slope=2.0, intercept=0.0)
        
        np.testing.assert_array_almost_equal(residuals, np.zeros(4))
    
    def test_residualize_target_with_noise(self):
        """Test de résidualisation avec bruit."""
        X = np.array([[1, 0], [2, 0], [3, 0], [4, 0]], dtype=float)
        noise = np.array([0.1, -0.1, 0.2, -0.2])
        y = 2 * X[:, 0] + noise  # y = 2x + noise
        
        residuals = residualize_target(X, y, 0, slope=2.0, intercept=0.0)
        
        np.testing.assert_array_almost_equal(residuals, noise)
    
    def test_residualize_feature(self):
        """Test de résidualisation d'une feature."""
        # X[:, 1] = 2 * X[:, 0]
        X = np.array([
            [1, 2, 0],
            [2, 4, 0],
            [3, 6, 0],
            [4, 8, 0]
        ], dtype=float)
        
        residuals = residualize_feature(X, regression_feature_idx=0, target_feature_idx=1)
        
        # Les résidus devraient être proches de 0
        np.testing.assert_array_almost_equal(residuals, np.zeros(4), decimal=5)
    
    def test_transform_data_after_regression(self):
        """Test de la transformation complète des données."""
        X = np.array([
            [1, 2, 5],
            [2, 4, 5],
            [3, 6, 5],
            [4, 8, 5]
        ], dtype=float)
        y = 2 * X[:, 0] + np.array([0.1, -0.1, 0.2, -0.2])
        
        X_trans, y_trans = transform_data_after_regression(
            X=X,
            y=y,
            regression_feature_idx=0,
            slope=2.0,
            intercept=0.0,
            continuous_features=[1],
            categorical_features=[2]
        )
        
        # Y transformé devrait être les résidus
        np.testing.assert_array_almost_equal(y_trans, np.array([0.1, -0.1, 0.2, -0.2]))
        
        # X[:, 2] (catégorielle) devrait être inchangé
        np.testing.assert_array_equal(X_trans[:, 2], X[:, 2])


class TestSplits(unittest.TestCase):
    """Tests pour les fonctions de split."""
    
    def test_find_best_split_continuous_obvious(self):
        """Test de split avec séparation évidente."""
        X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]], dtype=float)
        X = np.hstack([X, np.zeros((8, 2))])
        y = np.array([0, 0, 0, 0, 10, 10, 10, 10], dtype=float)
        
        threshold, reduction = find_best_split_continuous(X, y, 0, min_samples_leaf=1)
        
        self.assertIsNotNone(threshold)
        self.assertTrue(4 < threshold < 5)
        self.assertGreater(reduction, 0)
    
    def test_find_best_split_continuous_no_split(self):
        """Test quand aucun split n'est possible."""
        X = np.array([[1]], dtype=float)  # Un seul échantillon
        X = np.hstack([X, np.zeros((1, 2))])
        y = np.array([5.0])
        
        threshold, reduction = find_best_split_continuous(X, y, 0, min_samples_leaf=1)
        
        # Pas assez d'échantillons pour splitter
        self.assertIsNone(threshold)
    
    def test_find_best_split_categorical(self):
        """Test de split catégoriel."""
        X = np.array([
            [1], [1], [1], [1],
            [2], [2], [2], [2],
            [3], [3], [3], [3]
        ], dtype=float)
        X = np.hstack([X, np.zeros((12, 2))])
        y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 10, 10, 10, 10], dtype=float)
        
        categories_left, reduction = find_best_split_categorical(X, y, 0, min_samples_leaf=1)
        
        self.assertIsNotNone(categories_left)
        self.assertGreater(reduction, 0)
        # Les catégories 1 et 2 (avec y faible) devraient être à gauche
        self.assertTrue(1 in categories_left or 2 in categories_left)
    
    def test_partition_data_by_split_continuous(self):
        """Test de partitionnement par split continu."""
        X = np.array([[1, 0], [2, 0], [3, 0], [4, 0]], dtype=float)
        y = np.array([1, 2, 3, 4], dtype=float)
        
        X_left, y_left, idx_left, X_right, y_right, idx_right = partition_data_by_split(
            X, y, feature_idx=0, threshold=2.5, is_categorical=False
        )
        
        np.testing.assert_array_equal(y_left, [1, 2])
        np.testing.assert_array_equal(y_right, [3, 4])
    
    def test_partition_data_by_split_categorical(self):
        """Test de partitionnement par split catégoriel."""
        X = np.array([[1, 0], [2, 0], [3, 0], [1, 0]], dtype=float)
        y = np.array([1, 2, 3, 4], dtype=float)
        
        X_left, y_left, idx_left, X_right, y_right, idx_right = partition_data_by_split(
            X, y, feature_idx=0, categories_left={1, 2}, is_categorical=True
        )
        
        np.testing.assert_array_equal(y_left, [1, 2, 4])  # X[:, 0] in {1, 2}
        np.testing.assert_array_equal(y_right, [3])  # X[:, 0] = 3


class TestEvaluation(unittest.TestCase):
    """Tests pour les fonctions d'évaluation."""
    
    def test_evaluate_regression_node(self):
        """Test de l'évaluation d'un noeud de régression."""
        X = np.array([[1, 0], [2, 0], [3, 0], [4, 0]], dtype=float)
        y = np.array([2, 4, 6, 8], dtype=float)  # y = 2x
        
        intercept, slope, reduction, r2 = evaluate_regression_node(X, y, 0)
        
        self.assertAlmostEqual(slope, 2.0, places=5)
        self.assertAlmostEqual(intercept, 0.0, places=5)
        self.assertAlmostEqual(r2, 1.0, places=5)
        self.assertGreater(reduction, 0)
    
    def test_evaluate_split_node_continuous(self):
        """Test de l'évaluation d'un noeud de split continu."""
        X = np.array([[1], [2], [3], [4], [5], [6]], dtype=float)
        X = np.hstack([X, np.zeros((6, 2))])
        y = np.array([0, 0, 0, 10, 10, 10], dtype=float)
        
        result = evaluate_split_node(X, y, 0, is_categorical=False, min_samples_leaf=1)
        
        self.assertTrue(result['valid'])
        self.assertIsNotNone(result['threshold'])
        self.assertGreater(result['reduction'], 0)


class TestMetrics(unittest.TestCase):
    """Tests pour les métriques."""
    
    def test_compute_bic(self):
        """Test du calcul BIC."""
        bic = compute_bic(sse=100, n_samples=100, n_parameters=5)
        
        self.assertTrue(np.isfinite(bic))
    
    def test_compute_aic(self):
        """Test du calcul AIC."""
        aic = compute_aic(sse=100, n_samples=100, n_parameters=5)
        
        self.assertTrue(np.isfinite(aic))
    
    def test_compute_adjusted_r_squared(self):
        """Test du R² ajusté."""
        r2_adj = compute_adjusted_r_squared(r_squared=0.9, n_samples=100, n_predictors=5)
        
        self.assertLess(r2_adj, 0.9)  # R² ajusté est toujours <= R²
        self.assertGreater(r2_adj, 0)


class TestFeatureTypeDetection(unittest.TestCase):
    """Tests pour la détection des types de features."""
    
    def test_detect_continuous_features(self):
        """Test de détection des features continues."""
        X = np.random.randn(100, 3)  # Valeurs continues
        
        continuous, categorical = detect_feature_types(X, max_categories=10)
        
        # Toutes devraient être continues
        self.assertEqual(len(continuous), 3)
        self.assertEqual(len(categorical), 0)
    
    def test_detect_categorical_features(self):
        """Test de détection des features catégorielles."""
        X = np.array([
            [1, 0, 1],
            [2, 1, 0],
            [1, 0, 1],
            [3, 1, 0]
        ], dtype=float)
        
        continuous, categorical = detect_feature_types(X, max_categories=5)
        
        # Toutes ont peu de valeurs uniques et sont entières
        self.assertEqual(len(categorical), 3)
    
    def test_detect_mixed_features(self):
        """Test avec mélange de features."""
        np.random.seed(42)
        X = np.column_stack([
            np.random.randn(100),  # Continue
            np.random.randint(0, 3, 100),  # Catégorielle
            np.random.randn(100) * 100  # Continue
        ])
        
        continuous, categorical = detect_feature_types(X, max_categories=5)
        
        self.assertIn(0, continuous)
        self.assertIn(1, categorical)
        self.assertIn(2, continuous)
    
    def test_explicit_categorical(self):
        """Test avec features catégorielles explicitement spécifiées."""
        X = np.random.randn(100, 3)
        
        continuous, categorical = detect_feature_types(X, categorical_features=[1, 2])
        
        self.assertIn(0, continuous)
        self.assertIn(1, categorical)
        self.assertIn(2, categorical)


if __name__ == '__main__':
    unittest.main(verbosity=2)
