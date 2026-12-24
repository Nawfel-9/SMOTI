/** French labels for the figures. The build stops if a label has no translation. */
export const labels: Record<string, string> = {
  'Decision tree, 8 leaves': 'Arbre de décision, 8 feuilles', 'SMOTI, 2 leaves': 'SMOTI, 2 feuilles',
  Split: 'Partition', yes: 'oui', no: 'non', 'divides the rows': 'divise les lignes', 'two branches': 'deux branches',
  Regression: 'Régression', 'what is left of y': 'ce qui reste de y', 'keeps all the rows': 'garde toutes les lignes', 'one branch': 'une branche',
  Leaf: 'Feuille', mean: 'moyenne', 'ends the path': 'termine le chemin', 'mean of what is left': 'moyenne de ce qui reste',
  'Fit one line': 'Ajuster une droite', subtract: 'soustraire', 'What is left': 'Ce qui reste', 'split here': 'couper ici',
  'Hidden rule': 'Règle cachée', 'if x₂ is positive': 'si x₂ est positif', otherwise: 'sinon', 'plus noise, 400 rows': 'plus du bruit, 400 lignes',
  'Tree found by SMOTI': 'Arbre trouvé par SMOTI', '203 rows': '203 lignes', '197 rows': '197 lignes', '−0.15 or 0.02': '−0,15 ou 0,02',
  '−0.01 + 2.01 x₁': '−0,01 + 2,01 x₁', '−1.01 x₃': '−1,01 x₃', '4.04 + 2.03 x₁': '4,04 + 2,03 x₁', '+0.98 x₃': '+0,98 x₃',
  'slope of x₁': 'pente de x₁', 'slope of x₃': 'pente de x₃', 'almost nothing left': 'presque plus rien',
  'Straight lines only': 'Droites seulement', 'Jumps only': 'Sauts seulement', 'Lines and jumps': 'Droites et sauts',
  'decision tree': 'arbre de décision', 'linear regression': 'régression linéaire', 'R² on new data': 'R² sur de nouvelles données',
  'R² on test data': 'R² sur les données de test', 'random forest, 50 trees': 'forêt aléatoire, 50 arbres', 'α = 0.8': 'α = 0,8', '0.35 and 0.2': '0,35 et 0,2',
  'number of leaves, logarithmic scale': 'nombre de feuilles, échelle logarithmique',
};
export const same = /^(?:[a-c]|x|y|SMOTI|x ≤ θ|β₀ \+ β₁ x|x₂ ≤ 0|y = .*)$/;
export const patterns: [RegExp, string][] = [];
export const altFr: Record<number, string> = {
  1: 'Les mêmes points ajustés par un escalier de huit marches et par deux segments de droite.',
  2: 'Une partition envoie les lignes à gauche ou à droite. Une régression soustrait une droite et garde toutes les lignes ensemble. Une feuille ajoute une constante.',
  3: 'À gauche, les points et une droite ajustée. À droite, après soustraction, les valeurs restantes révèlent un saut en x = 6.',
  4: 'L’arbre obtenu : une partition de x2 en zéro, puis deux régressions de chaque côté. Les coefficients correspondent à la formule cachée.',
  5: 'SMOTI égale le meilleur modèle sur les droites et sur les sauts, et bat les deux quand ils sont mélangés.',
  6: 'Précision selon le nombre de feuilles. SMOTI avec 46 feuilles égale un arbre de décision de 189 feuilles ; une forêt aléatoire fait mieux que les deux.',
};
