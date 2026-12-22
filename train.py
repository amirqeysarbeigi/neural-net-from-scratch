"""Evaluate a NumPy MLP on the California housing regression problem."""

import argparse
import json

import numpy as np
import pandas as pd
from network import FullyConnectedNet, sgd_momentum
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
CONFIGS = [
    ([64, 32], 0.01, 0.001),
    ([128, 64, 32], 0.01, 0.001),
    ([128, 64], 0.001, 0.0005),
    ([256, 128, 64], 0.005, 0.001),
    ([64], 0.01, 0.001),
]


def rmse(actual, pred):
    a, b = np.asarray(actual).reshape(-1), np.asarray(pred).reshape(-1)
    if a.size == 0 or a.shape != b.shape:
        raise ValueError("Expected paired predictions")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit(x, y, v, t, config, epochs=10):
    hidden, reg, rate = config
    rng = np.random.default_rng(42)
    np.random.seed(42)
    model = FullyConnectedNet(hidden, x.shape[1], 1, reg=reg)
    states = {k: {"learning_rate": rate, "momentum": 0.9} for k in model.params}
    best = float("inf")
    checkpoint = None
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 100):
            ids = order[start : start + 100]
            _, grads = model.loss(x[ids], y[ids])
            for k, p in model.params.items():
                value, states[k] = sgd_momentum(p, grads[k], states[k])
                model.params[k] = value.astype(model.dtype)
        error = rmse(t, model.loss(v))
        history.append(error)
        if error < best:
            best = error
            checkpoint = {k: p.copy() for k, p in model.params.items()}
        for state in states.values():
            state["learning_rate"] *= 0.95
    if checkpoint is None:
        raise ValueError("No finite checkpoint")
    model.params = checkpoint
    return model, history


def run(df):
    x = df[COLUMNS].to_numpy()
    y = df.MedHouseVal.to_numpy(dtype=np.float32)
    tr, te = train_test_split(np.arange(len(y)), test_size=2500, random_state=42)
    tr, va = train_test_split(tr, test_size=2500, random_state=42)
    x = StandardScaler().fit(x[tr]).transform(x)
    runs = [fit(x[tr], y[tr], x[va], y[va], cfg) for cfg in CONFIGS]
    i = int(np.argmin([min(h) for _, h in runs]))
    net, history = runs[i]
    predictions = net.loss(x[te]).ravel()
    ridge = Ridge().fit(x[tr], y[tr]).predict(x[te])
    residual = y[te] - predictions
    return {
        "selected": CONFIGS[i],
        "best_epoch": int(np.argmin(history)) + 1,
        "validation_rmse": min(history),
        "test_rmse": rmse(y[te], predictions),
        "ridge_rmse": rmse(y[te], ridge),
        "residual_quantiles": np.quantile(residual, [0.1, 0.5, 0.9]).tolist(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--csv")
    path = cli.parse_args().csv
    if path:
        df = pd.read_csv(path)
    else:
        from sklearn.datasets import fetch_california_housing

        df = fetch_california_housing(as_frame=True).frame
    print(json.dumps(run(df), indent=2))
