# SMOTI

A regression tree that can draw straight lines, implemented from scratch in Python and NumPy.

**[Read the project report](https://nawfel-9.github.io/SMOTI/)** · [Lire le rapport en français](https://nawfel-9.github.io/SMOTI/fr/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/preview-dark.png">
  <img src="docs/preview-light.png" alt="The same points fitted by a decision tree with eight steps and by SMOTI with two straight lines">
</picture>

The same data, fitted by a decision tree (a) and by SMOTI (b).

SMOTI (*stepwise model tree induction*) adds a second kind of node to a decision tree. A **split** divides the rows, and a **regression** fits a line and passes on what is left. The result reads as a few simple formulas, each valid for one group of rows.

## Results

| Data | SMOTI | Decision tree | Linear regression |
|---|---|---|---|
| Straight lines and jumps (R²) | **0.975** | 0.902 | 0.713 |
| California Housing (R²) | 0.681 with 46 leaves | 0.682 with 189 leaves | 0.576 |

On real data the tree is smaller, not more accurate. Training on the 16,512 rows of California Housing takes 0.1 seconds.

## Quick start

```bash
git clone https://github.com/Nawfel-9/SMOTI
cd SMOTI
pip install -r requirements.txt
```

```python
import numpy as np
from smoti import SMOTITreeRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 3))
y = 2 * X[:, 0] + 4 * (X[:, 1] > 0) + rng.normal(size=400) * 0.3

model = SMOTITreeRegressor(max_depth=4, min_samples_leaf=10)
model.fit(X, y)
print(model.score(X, y))
model.print_tree()
```

## Structure

| Path | Content |
|---|---|
| `smoti/` | the algorithm: `tree.py`, `node.py`, `utils.py` |
| `examples/` | kinds of nodes, California Housing |
| `tests/` | automatic tests: `python -m pytest` |
| `docs/` | source of the report; `docs/evaluation/evaluate.py` repeats the measurements |

## Reference

D. Malerba, F. Esposito, M. Ceci, A. Appice. *Top-down induction of model trees with regression and splitting nodes.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 26(5), 612-625, 2004.

## Documentation

- **[Project report](https://nawfel-9.github.io/SMOTI/)**, in English and [French](https://nawfel-9.github.io/SMOTI/fr/): method, figures, measured results and limits.

## Authors

[Naoufal El Khamkhoumi](https://github.com/Nawfel-9), Mourad Boutrid, Yassine Mokhass. Supervised by Prof. M. Hosni (*Knowledge Data Discovery*, 2025/2026).
