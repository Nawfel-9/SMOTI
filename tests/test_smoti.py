import io
import sys

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from smoti import RegressionNode, SMOTITreeRegressor, SplitNode
from smoti.utils import best_categories, best_threshold, fit_line


def data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    return X, 2 * X[:, 0] + 4 * (X[:, 1] > 0) + rng.normal(size=n) * 0.3


def split_gain(y, left):
    sides = [y[left], y[~left]]
    return y.var(ddof=1) - sum(len(s) * (s.var(ddof=1) if len(s) > 1 else 0) for s in sides) / len(y)


@pytest.mark.parametrize("leaf", [1, 10])
@pytest.mark.parametrize("decimals", [1, 8])  # avec et sans valeurs égales
def test_threshold_is_the_best_of_all(leaf, decimals):
    X, y = data(80)
    x = X[:, 1].round(decimals)
    threshold, gain = best_threshold(x, y, leaf)
    values = np.unique(x)
    gains = [split_gain(y, x <= t) for t in (values[1:] + values[:-1]) / 2
             if leaf <= (x <= t).sum() <= len(x) - leaf]
    assert gain == pytest.approx(max(gains))
    assert split_gain(y, x <= threshold) == pytest.approx(gain)


def test_threshold_impossible():
    assert best_threshold(np.ones(20), np.arange(20.0), 5) == (None, 0.0)


def test_categories_are_grouped_by_their_mean():
    x = np.repeat([1.0, 2.0, 3.0, 4.0], 10)
    y = np.where(np.isin(x, [1, 3]), 0.0, 5.0)
    left, gain = best_categories(x, y, 5)
    assert sorted(left) == [1, 3]
    assert gain == pytest.approx(y.var(ddof=1))


def test_lines_match_numpy():
    X, y = data()
    intercept, slope = fit_line(X[:, 0], y)
    assert [slope, intercept] == pytest.approx(np.polyfit(X[:, 0], y, 1))


def test_linear_data_needs_no_split():
    X, _ = data()
    y = 1 + 2 * X[:, 0] - 3 * X[:, 2]
    model = SMOTITreeRegressor().fit(X, y)
    assert model.get_n_nodes()["split"] == 0
    assert model.score(X, y) == pytest.approx(1)


def test_correlated_variables_are_not_counted_twice():
    X, _ = data()
    X[:, 1] = X[:, 0] + 0.1 * X[:, 1]
    y = X[:, 0] + X[:, 1]
    assert SMOTITreeRegressor(min_improvement=1e-6).fit(X, y).score(X, y) == pytest.approx(1)


def test_splits_alone_give_the_tree_of_scikit_learn():
    X, y = data()
    ours = SMOTITreeRegressor(max_depth=2, min_samples_leaf=20, alpha=0, min_improvement=0).fit(X, y)
    theirs = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20).fit(X, y)
    assert ours.predict(X) == pytest.approx(theirs.predict(X))


def test_alpha_chooses_the_kind_of_node():
    X, y = data()
    assert isinstance(SMOTITreeRegressor(alpha=0.9).fit(X, y).root_, RegressionNode)
    assert isinstance(SMOTITreeRegressor(alpha=0.1).fit(X, y).root_, SplitNode)


def test_category_and_one_row():
    X, y = data()
    X[:, 2] = np.arange(len(X)) % 4
    y = y + 10 * (X[:, 2] == 2)
    model = SMOTITreeRegressor().fit(X, y)
    assert model.categorical_features_ == [2]
    assert model.score(X, y) > 0.95
    assert model.predict(X[0]).shape == (1,)
    assert model.get_feature_importances().sum() == pytest.approx(1)


def test_missing_values_are_refused():
    X, y = data()
    X[3, 1] = np.nan
    with pytest.raises(ValueError):
        SMOTITreeRegressor().fit(X, y)


def test_tree_can_be_printed_in_any_terminal(monkeypatch):
    X, y = data()
    model = SMOTITreeRegressor(max_depth=3).fit(X, y)
    terminal = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(sys, "stdout", terminal)
    model.print_tree()
