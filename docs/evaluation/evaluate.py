"""Measure SMOTI and write the values used by the documentation figures.

    python docs/evaluation/evaluate.py

Prints the tables of the results chapter and writes docs/src/data/results.json.
California Housing is downloaded by scikit-learn on the first run (0.4 MB).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from smoti import SMOTITreeRegressor
from smoti.node import LeafNode, RegressionNode, SplitNode


def linear(x, rng):
    return 2 * x[:, 0] + 3 * x[:, 1] - 1.5 * x[:, 2]


def jumps(x, rng):
    return 5.0 * (x[:, 0] > 0) + 3 * (x[:, 1] > 0.5) - 2 * ((x[:, 0] < 0) & (x[:, 2] > 0))


def mixed(x, rng):
    return 2 * x[:, 0] + 4 * (x[:, 1] > 0) + x[:, 2] * np.where(x[:, 1] > 0, 1, -1)


DATASETS = {"linear": linear, "jumps": jumps, "mixed": mixed}


def sample(function, n, seed, noise=0.3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return x, function(x, rng) + rng.normal(size=n) * noise


def describe(node):
    """The fitted tree as nested dictionaries."""
    if isinstance(node, LeafNode):
        return {"kind": "leaf", "value": round(node.prediction_value, 2), "n": node.n_samples}
    if isinstance(node, RegressionNode):
        return {"kind": "regression", "x": node.feature_index, "a": round(float(node.intercept), 2),
                "b": round(float(node.slope), 2), "n": node.n_samples, "child": describe(node.child)}
    return {"kind": "split", "x": node.feature_index, "at": round(float(node.threshold), 2), "n": node.n_samples,
            "left": describe(node.left_child), "right": describe(node.right_child)}


def synthetic():
    """Average test R² over 20 random datasets, all trees limited to the same depth."""
    models = {
        "SMOTI": lambda: SMOTITreeRegressor(max_depth=5, min_samples_leaf=10),
        "Decision tree": lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=10),
        "Linear regression": LinearRegression,
    }
    table, nodes = {}, {}
    for name, function in DATASETS.items():
        scores = {m: [] for m in models}
        kinds = []
        for seed in range(20):
            x, y = sample(function, 400, seed)
            x_test, y_test = sample(function, 2000, 1000 + seed)
            for m, make in models.items():
                model = make().fit(x, y)
                scores[m].append(model.score(x_test, y_test))
                if m == "SMOTI":
                    kinds.append([model.n_nodes_[k] for k in ("regression", "split", "leaf")])
        table[name] = {m: round(float(np.mean(s)), 3) for m, s in scores.items()}
        nodes[name] = np.mean(kinds, axis=0).round(1).tolist()
        print(f"{name:8}", table[name], "regression/split/leaf nodes", nodes[name])
    return {"scores": table, "nodes": nodes}


def one_variable():
    """The drawing of chapter 1: one variable, one jump, one slope."""
    rng = np.random.default_rng(4)
    x = np.sort(rng.uniform(0, 10, 160))
    truth = lambda v: 0.9 * v + 4.0 * (v > 6)
    y = truth(x) + rng.normal(size=len(x)) * 0.6
    grid = np.linspace(0, 10, 301)
    smoti = SMOTITreeRegressor(max_depth=4, min_samples_leaf=10).fit(x[:, None], y)
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10).fit(x[:, None], y)
    r = lambda v: np.round(v, 2).tolist()
    return {
        "x": r(x), "y": r(y), "grid": r(grid),
        "smoti": r(smoti.predict(grid[:, None])), "tree": r(tree.predict(grid[:, None])),
        "smoti_leaves": smoti.get_n_leaves(), "tree_leaves": int(tree.get_n_leaves()),
        "smoti_rmse": round(float(np.sqrt(np.mean((smoti.predict(grid[:, None]) - truth(grid)) ** 2))), 2),
        "tree_rmse": round(float(np.sqrt(np.mean((tree.predict(grid[:, None]) - truth(grid)) ** 2))), 2),
    }


def housing():
    data = fetch_california_housing()
    x, x_test, y, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)
    common = {"max_depth": 8, "min_samples_leaf": 20}
    models = {
        "Linear regression": LinearRegression(),
        "Decision tree": DecisionTreeRegressor(**common, random_state=42),
        **{f"SMOTI {a}": SMOTITreeRegressor(**common, alpha=a, min_improvement=0.001) for a in (0.2, 0.35, 0.5, 0.65, 0.8)},
        "SMOTI default": SMOTITreeRegressor(**common),
        "Random forest": RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42, n_jobs=4),
    }
    rows, importances = {}, {}
    print("\nCalifornia Housing")
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(x, y)
        seconds = time.perf_counter() - start
        predicted = model.predict(x_test)
        row = {
            "r2_train": round(float(model.score(x, y)), 3),
            "r2": round(float(model.score(x_test, y_test)), 3),
            "mae": round(float(np.abs(predicted - y_test).mean()), 3),
            "worst": round(float(np.abs(predicted - y_test).max()), 1),
            "seconds": round(seconds, 2),
        }
        if isinstance(model, SMOTITreeRegressor):
            row.update(model.n_nodes_)
            importances[name] = dict(zip(data.feature_names, model.get_feature_importances().round(3).tolist()))
        elif isinstance(model, DecisionTreeRegressor):
            row["leaf"] = int(model.get_n_leaves())
        rows[name] = row
        print(f"{name:18}", row, flush=True)
    return {"rows": rows, "importances": importances}


def main():
    x, y = sample(mixed, 400, 0)
    tree = SMOTITreeRegressor(max_depth=4, min_samples_leaf=10).fit(x, y)
    tree.print_tree()
    results = {"one": one_variable(), "synthetic": synthetic(), "tree": describe(tree.root_), "housing": housing()}
    print({k: v for k, v in results["one"].items() if "rmse" in k or "leaves" in k})
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
