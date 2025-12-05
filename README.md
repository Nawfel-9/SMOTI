# SMOTI - Stepwise Model Tree Induction

## 📋 Table des Matières

1. [Introduction](#introduction)
2. [Motivation](#motivation)
3. [Description de l'Algorithme SMOTI](#description-de-lalgorithme-smoti)
4. [Formalisation Mathématique](#formalisation-mathématique)
5. [Pseudocode](#pseudocode)
6. [Installation](#installation)
7. [Documentation de l'API](#documentation-de-lapi)
8. [Exemples d'Utilisation](#exemples-dutilisation)
9. [Discussion](#discussion)
10. [Référence](#référence)
11. [Auteurs](#auteurs)

---

## Introduction

**SMOTI** (Stepwise Model Tree Induction) est un algorithme d'apprentissage automatique pour la régression qui construit des **arbres de modèles** (*model trees*). Contrairement aux arbres de décision classiques qui prédisent des valeurs constantes dans les feuilles, SMOTI intègre des **modèles de régression linéaire** directement dans la structure de l'arbre.

L'algorithme SMOTI a été développé par Malerba, Esposito, Ceci et Appice et publié en 2004 dans IEEE Transactions on Pattern Analysis and Machine Intelligence.

### Qu'est-ce qu'un Arbre de Modèles ?

Un arbre de modèles est une généralisation des arbres de régression où :
- Les **nœuds internes** effectuent des partitionnements (splits) sur les variables d'entrée
- Les **feuilles** contiennent des modèles de régression linéaire au lieu de simples constantes

SMOTI va plus loin en introduisant deux types de nœuds internes :
1. **Nœuds de régression** : effectuent une régression linéaire simple sur une variable
2. **Nœuds de partitionnement (split)** : divisent les données selon une condition

---

## Motivation

### Problème Résolu

SMOTI résout le problème de la **régression** sur des données tabulaires en combinant les avantages de deux approches :

| Approche | Avantages | Inconvénients |
|----------|-----------|---------------|
| **Régression linéaire globale** | Capture les relations linéaires globales | Ne capture pas les non-linéarités locales |
| **Arbres de décision** | Capture les non-linéarités et interactions | Ignore les tendances linéaires globales |

SMOTI combine ces deux approches :
- Les **nœuds de régression** capturent les relations linéaires à différents niveaux de l'arbre
- Les **nœuds de split** permettent de modéliser les non-linéarités et interactions locales

### Cas d'Utilisation

SMOTI est particulièrement utile lorsque :
- Les données présentent des **tendances linéaires globales** avec des **variations locales**
- On souhaite un modèle **interprétable** qui montre explicitement les relations linéaires
- Les variables d'entrée sont un mélange de **continues et catégorielles**
- On veut éviter le surapprentissage des arbres de décision classiques sur des relations linéaires simples

---

## Description de l'Algorithme SMOTI

### Principe Général

SMOTI construit l'arbre de manière **descendante** (top-down) et **gloutonne** (greedy). À chaque nœud, l'algorithme évalue trois options :

1. **Créer une feuille** (critères d'arrêt atteints)
2. **Ajouter un nœud de régression** sur une variable continue
3. **Ajouter un nœud de split** sur une variable (continue ou catégorielle)

### Types de Nœuds

#### 1. Nœud de Régression

Un nœud de régression effectue une **régression linéaire simple** sur une variable continue sélectionnée :

$$\hat{y} = \beta_0 + \beta_1 \cdot X_j$$

Après la régression :
- La **variable cible** $Y$ est remplacée par ses **résidus** : $Y' = Y - \hat{y}$
- Les autres **variables continues** sont également transformées (résidualisation)
- L'arbre continue sa construction avec les données transformées

Cette transformation permet de "retirer" l'effet de la variable $X_j$ avant de continuer, capturant ainsi progressivement les effets linéaires.

#### 2. Nœud de Split

Un nœud de split partitionne les données selon une condition :
- **Variable continue** : $X_j \leq \theta$ (seuil)
- **Variable catégorielle** : $X_j \in \{c_1, c_2, ...\}$ (ensemble de catégories)

Les données sont divisées en deux sous-ensembles, et l'algorithme continue récursivement sur chaque branche.

#### 3. Nœud Feuille

Quand les critères d'arrêt sont atteints, une feuille est créée avec une **valeur de prédiction constante** égale à la moyenne des résidus restants.

### Prédiction Finale

Pour prédire la valeur d'un nouvel échantillon :
1. Parcourir l'arbre de la racine à une feuille
2. **Accumuler** les contributions de chaque nœud de régression rencontré
3. **Ajouter** la valeur de la feuille

$$\hat{y} = \sum_{i \in \text{chemin}} (\beta_{0,i} + \beta_{1,i} \cdot X_{j_i}) + \text{valeur feuille}$$

---

## Formalisation Mathématique

### Notations

| Symbole | Description |
|---------|-------------|
| $X \in \mathbb{R}^{n \times p}$ | Matrice des données d'entrée ($n$ échantillons, $p$ variables) |
| $Y \in \mathbb{R}^n$ | Vecteur cible |
| $X_j$ | La $j$-ème variable (colonne de $X$) |
| $\beta_0, \beta_1$ | Coefficients de régression (intercept, pente) |
| $\theta$ | Seuil de split pour variable continue |

### Régression Linéaire Simple

Pour une variable $X_j$, les coefficients sont calculés par moindres carrés :

$$\beta_1 = \frac{\sum_{i=1}^{n} (X_{ij} - \bar{X}_j)(Y_i - \bar{Y})}{\sum_{i=1}^{n} (X_{ij} - \bar{X}_j)^2}$$

$$\beta_0 = \bar{Y} - \beta_1 \bar{X}_j$$

### Transformation des Données (Résidualisation)

Après un nœud de régression sur $X_j$ :

**Transformation de la cible :**
$$Y' = Y - (\beta_0 + \beta_1 \cdot X_j)$$

**Transformation des autres variables continues $X_k$ ($k \neq j$) :**
$$X'_k = X_k - (\gamma_0^{(k)} + \gamma_1^{(k)} \cdot X_j)$$

où $\gamma_0^{(k)}$ et $\gamma_1^{(k)}$ sont les coefficients de la régression de $X_k$ sur $X_j$.

### Critère de Sélection

À chaque nœud, on compare :

**Réduction d'erreur pour la régression :**
$$\Delta_{reg} = SSE_{before} - SSE_{after} = \sum_i (Y_i - \bar{Y})^2 - \sum_i (Y_i - \hat{Y}_i)^2$$

**Réduction de variance pour le split :**
$$\Delta_{split} = Var(Y) - \left(\frac{n_L}{n} Var(Y_L) + \frac{n_R}{n} Var(Y_R)\right)$$

Le choix se fait en comparant ces réductions normalisées et pondérées par le paramètre $\alpha$.

### Critères d'Arrêt

1. **Profondeur maximale** : $depth \geq max\_depth$
2. **Échantillons minimum** : $n < min\_samples\_split$
3. **Échantillons par feuille** : $n < 2 \times min\_samples\_leaf$
4. **Amélioration minimale** : $\max(\Delta_{reg}, \Delta_{split}) < min\_improvement$
5. **Variance nulle** : $Var(Y) \approx 0$

---

## Pseudocode

```
Algorithme SMOTI_Build_Tree(X, Y, depth, variables_disponibles)
│
├── SI critère_arrêt_atteint(X, Y, depth) ALORS
│   └── RETOURNER créer_feuille(moyenne(Y))
│
├── meilleure_régression ← évaluer_régressions(X, Y, variables_continues)
├── meilleur_split ← évaluer_splits(X, Y, toutes_variables)
│
├── score_reg ← normaliser(réduction_régression) × α
├── score_split ← normaliser(réduction_split) × (1 - α)
│
├── SI max(score_reg, score_split) < amélioration_min ALORS
│   └── RETOURNER créer_feuille(moyenne(Y))
│
├── SI score_reg ≥ score_split ALORS
│   │   # Créer un nœud de régression
│   ├── nœud ← RegressionNode(variable_j, β₀, β₁)
│   ├── Y' ← résidualiser_cible(Y, X_j, β₀, β₁)
│   ├── X' ← résidualiser_variables(X, X_j)
│   ├── variables' ← variables_disponibles - {j}
│   ├── nœud.enfant ← SMOTI_Build_Tree(X', Y', depth+1, variables')
│   └── RETOURNER nœud
│
└── SINON
    │   # Créer un nœud de split
    ├── nœud ← SplitNode(variable_j, seuil_θ)
    ├── (X_L, Y_L), (X_R, Y_R) ← partitionner(X, Y, variable_j, θ)
    ├── nœud.gauche ← SMOTI_Build_Tree(X_L, Y_L, depth+1, variables)
    ├── nœud.droite ← SMOTI_Build_Tree(X_R, Y_R, depth+1, variables)
    └── RETOURNER nœud
```

### Diagramme de Décision

```
                    ┌─────────────────────┐
                    │   Début du nœud     │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │ Critères d'arrêt ?  │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              │ OUI            │                │ NON
              ▼                │                ▼
    ┌─────────────────┐        │     ┌─────────────────────┐
    │ Créer Feuille   │        │     │ Évaluer régressions │
    │ (moyenne de Y)  │        │     │   et splits         │
    └─────────────────┘        │     └──────────┬──────────┘
                               │                │
                               │     ┌──────────▼──────────┐
                               │     │ Amélioration        │
                               │     │   suffisante ?      │
                               │     └──────────┬──────────┘
                               │                │
                               │   ┌────────────┼────────────┐
                               │   │ NON        │            │ OUI
                               │   ▼            │            ▼
                               │ ┌─────────┐    │  ┌─────────────────┐
                               │ │ Feuille │    │  │ Régression ou   │
                               │ └─────────┘    │  │    Split ?      │
                               │                │  └────────┬────────┘
                               │                │           │
                               │                │  ┌────────┴────────┐
                               │                │  │                 │
                               │                ▼  ▼                 ▼
                               │        ┌───────────────┐   ┌───────────────┐
                               │        │ Nœud Régress. │   │ Nœud Split    │
                               │        │ + Résidualise │   │ + Partitionne │
                               │        │ + Récursion   │   │ + 2 Récursions│
                               │        └───────────────┘   └───────────────┘
```

---

## Installation

### Prérequis

- Python 3.8+
- NumPy
- SciPy
- scikit-learn

### Installation

```bash
# Installer les dépendances
pip install -r requirements.txt
```

Ou manuellement :

```bash
pip install numpy scipy scikit-learn
```

---

## Documentation de l'API

### Classe Principale : `SMOTITreeRegressor`

```python
from smoti import SMOTITreeRegressor
```

#### Constructeur

```python
SMOTITreeRegressor(
    max_depth=10,           # Profondeur maximale de l'arbre
    min_samples_leaf=5,     # Minimum d'échantillons par feuille
    min_samples_split=10,   # Minimum d'échantillons pour tenter un split
    min_improvement=0.01,   # Amélioration minimale requise
    alpha=0.5,              # Pondération régression vs split (0-1)
    categorical_features=None  # Liste des indices des variables catégorielles
)
```

#### Paramètres

| Paramètre | Type | Description |
|-----------|------|-------------|
| `max_depth` | int | Profondeur maximale de l'arbre. Limite la complexité du modèle. |
| `min_samples_leaf` | int | Nombre minimum d'échantillons requis dans chaque feuille. |
| `min_samples_split` | int | Nombre minimum d'échantillons requis pour effectuer un split. |
| `min_improvement` | float | Amélioration minimale (relative) requise pour ajouter un nœud. |
| `alpha` | float | Pondération entre régression (1) et split (0). Valeur entre 0 et 1. |
| `categorical_features` | list | Indices des variables catégorielles. Auto-détection si None. |

#### Méthodes Principales

##### `fit(X, y)`

Entraîne le modèle SMOTI sur les données.

```python
model.fit(X_train, y_train)
```

**Paramètres :**
- `X` : array-like de forme (n_samples, n_features) - Données d'entraînement
- `y` : array-like de forme (n_samples,) - Valeurs cibles

**Retourne :** self (l'objet ajusté)

##### `predict(X)`

Prédit les valeurs cibles pour de nouveaux échantillons.

```python
y_pred = model.predict(X_test)
```

**Paramètres :**
- `X` : array-like de forme (n_samples, n_features)

**Retourne :** ndarray de forme (n_samples,)

##### `score(X, y)`

Calcule le coefficient de détermination R².

```python
r2 = model.score(X_test, y_test)
```

**Retourne :** float - Score R² entre 0 et 1

##### `print_tree()`

Affiche la structure de l'arbre dans la console.

```python
model.print_tree()
```

##### `get_feature_importances()`

Retourne l'importance de chaque variable.

```python
importances = model.get_feature_importances()
```

**Retourne :** ndarray de forme (n_features,) - Importances normalisées

#### Attributs (après fit)

| Attribut | Type | Description |
|----------|------|-------------|
| `root_` | Node | Nœud racine de l'arbre |
| `n_features_` | int | Nombre de variables |
| `tree_depth_` | int | Profondeur de l'arbre |
| `n_nodes_` | dict | Nombre de nœuds par type |

---

## Exemples d'Utilisation

### Exemple 1 : Régression Simple

```python
import numpy as np
from smoti import SMOTITreeRegressor

# Générer des données synthétiques
np.random.seed(42)
n_samples = 500
X = np.random.randn(n_samples, 3)

# y = 2*X0 + 3*X1 + effets non-linéaires + bruit
y = 2*X[:, 0] + 3*X[:, 1] + np.where(X[:, 2] > 0, 5, 0) + np.random.randn(n_samples)*0.5

# Créer et entraîner le modèle
model = SMOTITreeRegressor(max_depth=5, min_samples_leaf=10)
model.fit(X, y)

# Prédictions
y_pred = model.predict(X)

# Évaluation
print(f"R² Score: {model.score(X, y):.4f}")
print(f"Profondeur de l'arbre: {model.get_depth()}")
print(f"Nombre de feuilles: {model.get_n_leaves()}")

# Afficher la structure de l'arbre
model.print_tree()
```

### Exemple 2 : Avec Données Réelles (California Housing)

```python
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from smoti import SMOTITreeRegressor

# Charger les données
data = fetch_california_housing()
X, y = data.data, data.target

# Diviser en train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Créer le modèle SMOTI
model = SMOTITreeRegressor(
    max_depth=8,
    min_samples_leaf=20,
    min_improvement=0.001,
    alpha=0.6
)

# Entraîner
model.fit(X_train, y_train)

# Évaluer
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

print("=== Résultats ===")
print(f"R² Train: {r2_score(y_train, y_pred_train):.4f}")
print(f"R² Test:  {r2_score(y_test, y_pred_test):.4f}")
print(f"MSE Test: {mean_squared_error(y_test, y_pred_test):.4f}")
print(f"\nStructure de l'arbre:")
print(f"  - Profondeur: {model.get_depth()}")
print(f"  - Noeuds: {model.get_n_nodes()}")

# Importance des variables
importances = model.get_feature_importances()
for name, imp in sorted(zip(data.feature_names, importances), 
                        key=lambda x: x[1], reverse=True):
    print(f"  {name}: {imp:.3f}")
```

### Exemple 3 : Comparaison avec d'autres Modèles

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from smoti import SMOTITreeRegressor
import numpy as np

# Données avec relations linéaires et non-linéaires
np.random.seed(42)
n = 1000
X = np.random.randn(n, 4)
y = (3*X[:, 0] + 2*X[:, 1]  # Partie linéaire globale
     + np.where(X[:, 2] > 0, X[:, 2]**2, -X[:, 2])  # Non-linéarité
     + np.random.randn(n)*0.3)

X_train, X_test = X[:800], X[800:]
y_train, y_test = y[:800], y[800:]

# Modèles
models = {
    "SMOTI": SMOTITreeRegressor(max_depth=6, alpha=0.5),
    "Decision Tree": DecisionTreeRegressor(max_depth=6),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(max_depth=6, n_estimators=10)
}

print("Comparaison des modèles:")
print("-" * 40)
for name, model in models.items():
    model.fit(X_train, y_train)
    r2_train = model.score(X_train, y_train)
    r2_test = model.score(X_test, y_test)
    print(f"{name:20} | Train R²: {r2_train:.3f} | Test R²: {r2_test:.3f}")
```

---

## Discussion

### Avantages de SMOTI

1. **Capture des relations linéaires globales**
   - Contrairement aux arbres de décision classiques, SMOTI identifie explicitement les tendances linéaires
   - Évite de créer des escaliers pour approximer des lignes droites

2. **Interprétabilité**
   - Structure d'arbre explicite et visualisable
   - Les coefficients de régression à chaque nœud sont directement interprétables
   - On peut tracer le "chemin" d'une prédiction

3. **Flexibilité**
   - Combine linéarité (globale) et non-linéarité (locale)
   - Gère naturellement les variables continues et catégorielles
   - Le paramètre α permet de contrôler le compromis régression/split

4. **Généralisation**
   - Souvent meilleure généralisation que les arbres de décision purs sur des données avec tendances linéaires
   - Moins de surapprentissage sur les relations linéaires simples

### Inconvénients et Limitations

1. **Complexité computationnelle**
   - Évaluation de toutes les régressions possibles à chaque nœud
   - Transformation des données après chaque nœud de régression
   - Plus lent que les arbres de décision classiques

2. **Sensibilité aux paramètres**
   - Le choix de α influence fortement la structure de l'arbre
   - Nécessite souvent un réglage fin des hyperparamètres

3. **Hypothèses sur les données**
   - Suppose que certaines relations sont linéaires
   - Peut ne pas être optimal si les relations sont purement non-linéaires

4. **Interprétabilité relative**
   - Bien que plus interprétable que les forêts aléatoires, la combinaison de multiples régressions peut devenir complexe
   - La transformation des données (résidualisation) peut rendre l'interprétation moins intuitive

### Quand utiliser SMOTI ?

✅ **SMOTI est recommandé quand :**
- Les données présentent des tendances linéaires globales avec des variations locales
- L'interprétabilité du modèle est importante
- On souhaite comprendre quelles variables ont un effet linéaire
- Les arbres de décision classiques surapprentissent

❌ **SMOTI n'est pas recommandé quand :**
- Les relations sont purement non-linéaires sans composante linéaire
- La rapidité d'entraînement est critique
- On a un très grand nombre de variables (>100)
- Les données sont très éparses

### Prétraitement Recommandé

1. **Standardisation** : Recommandée pour une meilleure interprétation des coefficients
2. **Gestion des valeurs manquantes** : SMOTI ne gère pas nativement les NaN
3. **Encodage des catégorielles** : Les variables catégorielles doivent être numériques
4. **Détection des outliers** : Les régressions linéaires sont sensibles aux outliers

---

## Référence

### Article Original

> Malerba, D., Esposito, F., Ceci, M., & Appice, A. (2004). **Top-down induction of model trees with regression and splitting nodes.** *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 26(5), 612-625.

---

## Auteurs

### Étudiants

| Nom | Prénom | Rôle |
|-----|--------|------|
| EL KHAMKHOUMI | Naoufal |      |
| BOUTRID | Mourad |      |
| MOUKHASSE | Yassine |      |

### Encadrant

Professeur : Mr. **M. HOSSNI**

---

*Projet réalisé dans le cadre de Knowledge Data Discovery - [Année universitaire: 2025/2026]*
