"""Mini Project #2: compare kNN, decision tree and logistic regression on white wine quality.

Task: predict whether a white wine is "good" (quality 7 or higher) from 11 lab measurements.
Data: UCI Wine Quality (white), repaired by clean_data.py.

Run:  python experiment.py
Output: results printed, results.json and three charts in figures/
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from clean_data import load_clean

SEED = 42
N_REPEATS = 30
GOOD = 7  # a wine is "good" if its quality score is at least this

MODELS = {
    "kNN": (KNeighborsClassifier(), {"model__n_neighbors": list(range(1, 32, 2))}),
    "Decision tree": (DecisionTreeClassifier(random_state=SEED),
                      {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]}),
    "Logistic regression": (LogisticRegression(max_iter=10000),
                            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]}),
}


def tune(name, X_train, y_train, scale, seed):
    """Choose the hyperparameter by 5-fold cross-validation on the training data only (F1 score)."""
    model, grid = MODELS[name]
    steps = [("scale", StandardScaler() if scale else "passthrough"), ("model", model)]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return GridSearchCV(Pipeline(steps), grid, cv=cv, scoring="f1").fit(X_train, y_train)


def evaluate(estimator, X_test, y_test):
    pred = estimator.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def split(frame, seed):
    X = frame.drop(columns="quality")
    y = (frame["quality"] >= GOOD).astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def run(frame, scale, seed=SEED):
    """Tune and test all three models on one split of the given data."""
    X_train, X_test, y_train, y_test = split(frame, seed)
    rows, fitted = {}, {}
    for name in MODELS:
        search = tune(name, X_train, y_train, scale, seed)
        row = evaluate(search, X_test, y_test)
        row["cv_f1"] = search.best_score_
        row["best_params"] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        row["train_accuracy"] = accuracy_score(y_train, search.predict(X_train))
        rows[name], fitted[name] = row, search
    return rows, fitted, (X_train, X_test, y_train, y_test)


_, everything = load_clean()
data = everything.drop_duplicates().reset_index(drop=True)

results = {
    "sklearn_version": sklearn.__version__,
    "n_rows_file": len(everything), "n_duplicates": int(everything.duplicated().sum()),
    "n_samples": len(data), "n_features": data.shape[1] - 1,
    "n_good": int((data["quality"] >= GOOD).sum()),
}

# Experiment 1: main comparison. Experiment 2: the same without feature scaling.
results["main"], fitted, (X_train, X_test, y_train, y_test) = run(data, scale=True)
results["unscaled"] = run(data, scale=False)[0]
results["n_train"], results["n_test"] = len(y_train), len(y_test)
results["n_good_test"] = int(y_test.sum())
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
results["baseline_accuracy"] = accuracy_score(y_test, dummy.predict(X_test))

# Experiment 3: what happens if duplicate rows are left in?
results["with_duplicates"] = run(everything, scale=True)[0]
tr_X, te_X = split(everything, SEED)[:2]
seen = set(map(tuple, tr_X.values))
results["test_rows_also_in_training"] = float(np.mean([tuple(r) in seen for r in te_X.values]))

# Experiment 4: repeat with 30 different splits to see how much luck matters.
keys = ["accuracy", "recall", "f1"]
scores = {name: {k: [] for k in keys} for name in MODELS}
wins = {name: 0 for name in MODELS}
for seed in range(N_REPEATS):
    rows = run(data, scale=True, seed=seed)[0]
    best = max(r["f1"] for r in rows.values())
    for name, row in rows.items():
        for k in keys:
            scores[name][k].append(row[k])
        wins[name] += row["f1"] == best
results["repeated"] = {
    name: {f"{k}_{stat}": float(func(values))
           for k, values in scores[name].items()
           for stat, func in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max))}
    | {"best_or_tied": int(wins[name])}
    for name in MODELS
}

# Which measurements matter? Drop in test F1 when one column is shuffled.
features = list(X_test.columns)
results["importance"] = {}
for name in MODELS:
    imp = permutation_importance(fitted[name], X_test, y_test, scoring="f1",
                                 n_repeats=30, random_state=SEED).importances_mean
    order = np.argsort(imp)[::-1][:3]
    results["importance"][name] = [(features[i], float(imp[i])) for i in order]

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))

# ---------- Charts ----------
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "Calibri", "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False})
names = list(MODELS)
BLUE, ORANGE = "#1F5F8B", "#E08A1E"


def paired_bars(left, right, labels, title, path):
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
    for offset, values, label, color in ((-0.2, left, labels[0], ORANGE), (0.2, right, labels[1], BLUE)):
        bars = ax.bar(x + offset, values, 0.38, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Percent")
    ax.set_title(title)
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


paired_bars([results["unscaled"][n]["f1"] * 100 for n in names],
            [results["main"][n]["f1"] * 100 for n in names],
            ("Without scaling", "With scaling"), "F1 score and feature scaling", "figures/scaling.png")
paired_bars([results["main"][n]["accuracy"] * 100 for n in names],
            [results["main"][n]["recall"] * 100 for n in names],
            ("Accuracy", "Recall (good wines)"), "Test set results (scaled features)", "figures/metrics.png")

fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), dpi=200)
for ax, name in zip(axes, names):
    r = results["main"][name]
    m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    ax.imshow(m, cmap="Blues", vmin=0, vmax=m.sum(axis=1).max())
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=18,
                color="white" if v > m.sum(axis=1).max() / 2 else "black")
    ax.set_xticks([0, 1], ["Other", "Good"])
    ax.set_yticks([0, 1], ["Other", "Good"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
fig.tight_layout()
fig.savefig("figures/confusion.png")
