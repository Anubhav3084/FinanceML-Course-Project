import json
import numpy as np
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

FLOOR = 0.0005  # Basel III minimum PD


def _x(scores):
    p = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    return np.column_stack([np.log(p), -np.log(1 - p)])


def _pd(params, scores, shift=0.0):
    z = params['c'] + shift + _x(scores) @ np.array([params['a'], params['b']])
    return 1 / (1 + np.exp(-z))


def fit(scores, defaults, level_scores=None):
    X, y = _x(scores), np.asarray(defaults)
    lr = LogisticRegression(C=1e10, max_iter=2000).fit(X, y)
    w = lr.coef_[0]
    if (w < 0).any():
        keep = w >= 0
        lr = LogisticRegression(C=1e10, max_iter=2000).fit(X[:, keep], y)
        w = np.zeros(2)
        w[keep] = lr.coef_[0]
    params = {'a': float(w[0]), 'b': float(w[1]), 'c': float(lr.intercept_[0]), 'floor': FLOOR}
    if level_scores is not None:
        s = np.asarray(level_scores, dtype=float)
        params['c'] += brentq(lambda k: _pd(params, s, k).mean() - s.mean(), -20, 20)
    return params


def predict(params, scores):
    return np.maximum(params['floor'], _pd(params, scores))


def save(params, path):
    with open(path, 'w') as f:
        json.dump(params, f)


def load(path):
    with open(path) as f:
        return json.load(f)
