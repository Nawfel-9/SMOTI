"""
SMOTI - Stepwise Model Tree Induction

Implémentation de l'algorithme SMOTI pour la régression par arbres de modèles.

Référence:
    Malerba et al. (2004). Top-down induction of model trees with 
    regression and splitting nodes. IEEE TPAMI, 26(5), 612-625.
"""

from .tree import SMOTITreeRegressor

__all__ = ["SMOTITreeRegressor"]

from .tree import SMOTITreeRegressor
from .node import RegressionNode, SplitNode, LeafNode
