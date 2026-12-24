"""
SMOTI - Stepwise Model Tree Induction

Arbre de régression qui peut contenir des droites à tous les niveaux.

Référence:
    Malerba et al. (2004). Top-down induction of model trees with
    regression and splitting nodes. IEEE TPAMI, 26(5), 612-625.
"""

from .node import LeafNode, RegressionNode, SplitNode
from .tree import SMOTITreeRegressor

__all__ = ["SMOTITreeRegressor", "RegressionNode", "SplitNode", "LeafNode"]
