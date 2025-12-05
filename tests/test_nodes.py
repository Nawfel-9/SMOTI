"""
Tests pour les classes de noeuds de SMOTI.
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smoti.node import (
    Node,
    RegressionNode,
    SplitNode,
    LeafNode,
    count_nodes,
    get_tree_depth,
    print_tree
)


class TestLeafNode(unittest.TestCase):
    """Tests pour LeafNode."""
    
    def test_creation(self):
        """Test de la création d'un LeafNode."""
        leaf = LeafNode(depth=2, n_samples=10, prediction_value=5.0)
        
        self.assertEqual(leaf.depth, 2)
        self.assertEqual(leaf.n_samples, 10)
        self.assertEqual(leaf.prediction_value, 5.0)
    
    def test_prediction_constant(self):
        """Test de prédiction constante."""
        leaf = LeafNode(prediction_value=3.5)
        
        X = np.array([[1, 2], [3, 4], [5, 6]])
        accumulated = np.array([0.0, 1.0, 2.0])
        
        predictions = leaf.predict(X, accumulated)
        
        expected = np.array([3.5, 4.5, 5.5])  # accumulated + prediction_value
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_prediction_with_coefficients(self):
        """Test de prédiction avec coefficients additionnels."""
        leaf = LeafNode(
            prediction_value=1.0,
            coefficients=np.array([2.0]),
            feature_indices=[0]
        )
        
        X = np.array([[1], [2], [3]])
        accumulated = np.zeros(3)
        
        predictions = leaf.predict(X, accumulated)
        
        # y = 1.0 + 2.0 * X[:, 0] = [3, 5, 7]
        expected = np.array([3.0, 5.0, 7.0])
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_description(self):
        """Test de la description textuelle."""
        leaf = LeafNode(prediction_value=2.5)
        desc = leaf.get_description()
        
        self.assertIn("LeafNode", desc)
        self.assertIn("2.5", desc)


class TestRegressionNode(unittest.TestCase):
    """Tests pour RegressionNode."""
    
    def test_creation(self):
        """Test de la création d'un RegressionNode."""
        node = RegressionNode(
            depth=1,
            n_samples=50,
            feature_index=0,
            feature_name="X0",
            slope=2.0,
            intercept=1.0
        )
        
        self.assertEqual(node.depth, 1)
        self.assertEqual(node.feature_index, 0)
        self.assertEqual(node.slope, 2.0)
        self.assertEqual(node.intercept, 1.0)
    
    def test_set_child(self):
        """Test de l'ajout d'un enfant."""
        node = RegressionNode(feature_index=0, slope=1.0, intercept=0.0)
        leaf = LeafNode(prediction_value=0.0)
        
        node.set_child(leaf)
        
        self.assertIs(node.child, leaf)
    
    def test_prediction_simple(self):
        """Test de prédiction simple."""
        # y = 1 + 2*x
        node = RegressionNode(feature_index=0, slope=2.0, intercept=1.0)
        leaf = LeafNode(prediction_value=0.0)
        node.set_child(leaf)
        
        X = np.array([[0], [1], [2], [3]])
        accumulated = np.zeros(4)
        
        predictions = node.predict(X, accumulated)
        
        expected = np.array([1.0, 3.0, 5.0, 7.0])
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_prediction_accumulated(self):
        """Test avec prédiction accumulée."""
        node = RegressionNode(feature_index=0, slope=2.0, intercept=0.0)
        leaf = LeafNode(prediction_value=0.0)
        node.set_child(leaf)
        
        X = np.array([[1], [2]])
        accumulated = np.array([10.0, 20.0])
        
        predictions = node.predict(X, accumulated)
        
        # predictions = accumulated + (0 + 2*x) = [12, 24]
        expected = np.array([12.0, 24.0])
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_chained_regression_nodes(self):
        """Test de noeuds de régression en chaîne."""
        # Deux régressions: y = (1 + 2*x0) + (0.5 + 0.5*x1)
        node1 = RegressionNode(feature_index=0, slope=2.0, intercept=1.0)
        node2 = RegressionNode(feature_index=1, slope=0.5, intercept=0.5)
        leaf = LeafNode(prediction_value=0.0)
        
        node1.set_child(node2)
        node2.set_child(leaf)
        
        X = np.array([[1, 2], [2, 4]])
        accumulated = np.zeros(2)
        
        predictions = node1.predict(X, accumulated)
        
        # (1 + 2*1) + (0.5 + 0.5*2) = 3 + 1.5 = 4.5
        # (1 + 2*2) + (0.5 + 0.5*4) = 5 + 2.5 = 7.5
        expected = np.array([4.5, 7.5])
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_description(self):
        """Test de la description textuelle."""
        node = RegressionNode(feature_index=0, slope=2.0, intercept=1.0, feature_name="X0")
        desc = node.get_description()
        
        self.assertIn("RegressionNode", desc)
        self.assertIn("X0", desc)


class TestSplitNode(unittest.TestCase):
    """Tests pour SplitNode."""
    
    def test_creation_continuous(self):
        """Test de création pour variable continue."""
        node = SplitNode(
            depth=0,
            n_samples=100,
            feature_index=0,
            threshold=5.0,
            is_categorical=False
        )
        
        self.assertEqual(node.threshold, 5.0)
        self.assertFalse(node.is_categorical)
    
    def test_creation_categorical(self):
        """Test de création pour variable catégorielle."""
        node = SplitNode(
            depth=0,
            n_samples=100,
            feature_index=0,
            categories_left={1, 2, 3},
            is_categorical=True
        )
        
        self.assertTrue(node.is_categorical)
        self.assertEqual(node.categories_left, {1, 2, 3})
    
    def test_set_children(self):
        """Test de l'ajout des enfants."""
        node = SplitNode(feature_index=0, threshold=0.0)
        left = LeafNode(prediction_value=0.0)
        right = LeafNode(prediction_value=10.0)
        
        node.set_children(left, right)
        
        self.assertIs(node.left_child, left)
        self.assertIs(node.right_child, right)
    
    def test_go_left_continuous(self):
        """Test de la décision gauche/droite pour variable continue."""
        node = SplitNode(feature_index=0, threshold=5.0, is_categorical=False)
        
        self.assertTrue(node._go_left(np.array([3.0, 0])))  # 3 <= 5
        self.assertTrue(node._go_left(np.array([5.0, 0])))  # 5 <= 5
        self.assertFalse(node._go_left(np.array([7.0, 0])))  # 7 > 5
    
    def test_go_left_categorical(self):
        """Test de la décision gauche/droite pour variable catégorielle."""
        node = SplitNode(
            feature_index=0,
            categories_left={1, 2},
            is_categorical=True
        )
        
        self.assertTrue(node._go_left(np.array([1, 0])))
        self.assertTrue(node._go_left(np.array([2, 0])))
        self.assertFalse(node._go_left(np.array([3, 0])))
    
    def test_prediction_continuous(self):
        """Test de prédiction avec split continu."""
        node = SplitNode(feature_index=0, threshold=0.0, is_categorical=False)
        left = LeafNode(prediction_value=-10.0)
        right = LeafNode(prediction_value=10.0)
        node.set_children(left, right)
        
        X = np.array([[-1, 0], [0, 0], [1, 0], [2, 0]])
        accumulated = np.zeros(4)
        
        predictions = node.predict(X, accumulated)
        
        # -1 <= 0 -> left, 0 <= 0 -> left, 1 > 0 -> right, 2 > 0 -> right
        expected = np.array([-10.0, -10.0, 10.0, 10.0])
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_prediction_categorical(self):
        """Test de prédiction avec split catégoriel."""
        node = SplitNode(
            feature_index=0,
            categories_left={0, 1},
            is_categorical=True
        )
        left = LeafNode(prediction_value=0.0)
        right = LeafNode(prediction_value=100.0)
        node.set_children(left, right)
        
        X = np.array([[0, 0], [1, 0], [2, 0], [3, 0]])
        accumulated = np.zeros(4)
        
        predictions = node.predict(X, accumulated)
        
        expected = np.array([0.0, 0.0, 100.0, 100.0])
        np.testing.assert_array_almost_equal(predictions, expected)
    
    def test_description_continuous(self):
        """Test de description pour split continu."""
        node = SplitNode(feature_index=0, threshold=5.5, is_categorical=False, feature_name="age")
        desc = node.get_description()
        
        self.assertIn("SplitNode", desc)
        self.assertIn("age", desc)
        self.assertIn("5.5", desc)
    
    def test_description_categorical(self):
        """Test de description pour split catégoriel."""
        node = SplitNode(
            feature_index=0,
            categories_left={1, 2},
            is_categorical=True,
            feature_name="category"
        )
        desc = node.get_description()
        
        self.assertIn("SplitNode", desc)
        self.assertIn("category", desc)


class TestTreeFunctions(unittest.TestCase):
    """Tests pour les fonctions sur l'arbre."""
    
    def setUp(self):
        """Crée un arbre de test."""
        #        SplitNode
        #       /        \
        #   RegNode    LeafNode
        #     |
        #  LeafNode
        
        self.root = SplitNode(depth=0, n_samples=100, feature_index=0, threshold=0.0)
        self.reg_node = RegressionNode(
            depth=1, n_samples=50,
            feature_index=1, slope=1.0, intercept=0.0
        )
        self.leaf1 = LeafNode(depth=2, n_samples=50, prediction_value=0.0)
        self.leaf2 = LeafNode(depth=1, n_samples=50, prediction_value=5.0)
        
        self.reg_node.set_child(self.leaf1)
        self.root.set_children(self.reg_node, self.leaf2)
    
    def test_count_nodes(self):
        """Test du comptage des noeuds."""
        counts = count_nodes(self.root)
        
        self.assertEqual(counts['split'], 1)
        self.assertEqual(counts['regression'], 1)
        self.assertEqual(counts['leaf'], 2)
        self.assertEqual(counts['total'], 4)
    
    def test_count_nodes_empty(self):
        """Test du comptage pour un arbre vide."""
        counts = count_nodes(None)
        
        self.assertEqual(counts['total'], 0)
    
    def test_count_nodes_single_leaf(self):
        """Test du comptage pour une seule feuille."""
        leaf = LeafNode(prediction_value=0.0)
        counts = count_nodes(leaf)
        
        self.assertEqual(counts['leaf'], 1)
        self.assertEqual(counts['total'], 1)
    
    def test_get_tree_depth(self):
        """Test du calcul de profondeur."""
        depth = get_tree_depth(self.root)
        
        self.assertEqual(depth, 3)  # root -> reg_node -> leaf1
    
    def test_get_tree_depth_single_leaf(self):
        """Test de profondeur pour une seule feuille."""
        leaf = LeafNode(prediction_value=0.0)
        depth = get_tree_depth(leaf)
        
        self.assertEqual(depth, 1)
    
    def test_get_tree_depth_empty(self):
        """Test de profondeur pour arbre vide."""
        depth = get_tree_depth(None)
        
        self.assertEqual(depth, 0)
    
    def test_print_tree_no_error(self):
        """Test que print_tree ne génère pas d'erreur."""
        import io
        import sys
        
        # Capturer la sortie
        captured_output = io.StringIO()
        sys.stdout = captured_output
        
        try:
            print_tree(self.root)
        finally:
            sys.stdout = sys.__stdout__
        
        output = captured_output.getvalue()
        self.assertIn("SplitNode", output)
        self.assertIn("RegressionNode", output)
        self.assertIn("LeafNode", output)


class TestComplexTree(unittest.TestCase):
    """Tests pour des arbres plus complexes."""
    
    def test_deep_tree_prediction(self):
        """Test de prédiction sur un arbre profond."""
        # Construire un arbre: reg -> reg -> split -> 2 leaves
        reg1 = RegressionNode(feature_index=0, slope=1.0, intercept=0.0)
        reg2 = RegressionNode(feature_index=1, slope=2.0, intercept=0.0)
        split = SplitNode(feature_index=2, threshold=0.0, is_categorical=False)
        leaf_left = LeafNode(prediction_value=-5.0)
        leaf_right = LeafNode(prediction_value=5.0)
        
        reg1.set_child(reg2)
        reg2.set_child(split)
        split.set_children(leaf_left, leaf_right)
        
        # Test
        X = np.array([
            [1, 2, -1],  # x0=1, x1=2, x2=-1 (gauche)
            [3, 4, 1],   # x0=3, x1=4, x2=1 (droite)
        ])
        accumulated = np.zeros(2)
        
        predictions = reg1.predict(X, accumulated)
        
        # Échantillon 1: (0 + 1*1) + (0 + 2*2) + (-5) = 1 + 4 - 5 = 0
        # Échantillon 2: (0 + 1*3) + (0 + 2*4) + (5) = 3 + 8 + 5 = 16
        expected = np.array([0.0, 16.0])
        np.testing.assert_array_almost_equal(predictions, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
