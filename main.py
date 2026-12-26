"""Train and evaluate fraud detectors; write metrics and charts.

Split: stratified 60% train / 20% validation / 20% test (seed 42).
The decision threshold is chosen on validation only, then applied once
to the test set — the test set never influences tuning.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_data import generate
from model import (LogisticRegressionGD, average_precision, best_threshold,
                   build_features, metrics_at, roc_auc, rule_score)


def stratified_split(y, seed=42):
    rng = np.random.default_rng(seed)
    idx = {"train": [], "val": [], "test": []}
    for cls in (0, 1):
        ids = np.where(y == cls)[0]
        rng.shuffle(ids)
        n = len(ids)
        idx["train"].extend(ids[: int(0.6 * n)])
        idx["val"].extend(ids[int(0.6 * n): int(0.8 * n)])
        idx["test"].extend(ids[int(0.8 * n):])
    return {k: np.array(sorted(v)) for k, v in idx.items()}


def pr_curve(y, score):
    order = np.argsort(-score)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y) + 1)
    recall = tp / y.sum()
    return recall, precision


def main():
    os.makedirs("output", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_csv("data/transactions.csv", index=False)
    y = df["is_fraud"].to_numpy()
    splits = stratified_split(y)

    x_all = build_features(df)
    columns = list(x_all.columns)
    x = x_all.to_numpy()

    model = LogisticRegressionGD(lr=0.1, epochs=800)
    model.fit(x[splits["train"]], y[splits["train"]])
    prob = model.predict_proba(x)
    rules = rule_score(df)

    results = {"dataset": {"rows": int(len(df)), "fraud": int(y.sum()),
                           "fraud_rate_pct": round(100 * y.mean(), 3),
                           "customers": int(df.customer_id.nunique())},
               "split_sizes": {k: int(len(v)) for k, v in splits.items()}}
    for name, score in [("rule_baseline", rules), ("logistic_regression", prob)]:
        thr = best_threshold(y[splits["val"]], score[splits["val"]])
        test = metrics_at(y[splits["test"]], score[splits["test"]], thr)
        test["roc_auc"] = round(roc_auc(y[splits["test"]], score[splits["test"]]), 4)
        test["average_precision"] = round(
            average_precision(y[splits["test"]], score[splits["test"]]), 4)
        # Business view: how much fraud value is caught vs. missed on test.
        test_df = df.iloc[splits["test"]]
        caught = test_df[(score[splits["test"]] >= thr) & (y[splits["test"]] == 1)]
        missed = test_df[(score[splits["test"]] < thr) & (y[splits["test"]] == 1)]
        test["fraud_value_caught_eur"] = round(float(caught.amount.sum()), 2)
        test["fraud_value_missed_eur"] = round(float(missed.amount.sum()), 2)
        results[name] = test

    coef = sorted(zip(columns, model.w_), key=lambda t: -abs(t[1]))
    results["top_coefficients"] = [
        {"feature": f, "weight": round(float(w), 3)} for f, w in coef[:8]]
    results["training_loss"] = {"first": round(model.loss_history_[0], 4),
                                "last": round(model.loss_history_[-1], 4)}

    with open("output/metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # Charts
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, score in [("Rule baseline", rules), ("Logistic regression", prob)]:
        r, p = pr_curve(y[splits["test"]], score[splits["test"]])
        ax.plot(r, p, label=name)
    ax.set_xlabel("Recall (test)"); ax.set_ylabel("Precision (test)")
    ax.set_title("Precision-Recall — fraud is <1%, so this matters more than accuracy")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig("output/precision_recall.png", dpi=150); plt.close(fig)

    top = coef[:8][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([f for f, _ in top], [w for _, w in top],
            color=["#c0392b" if w > 0 else "#2471a3" for _, w in top])
    ax.set_xlabel("Standardised coefficient")
    ax.set_title("What drives the fraud score?")
    ax.grid(axis="x", alpha=0.3); fig.tight_layout()
    fig.savefig("output/coefficients.png", dpi=150); plt.close(fig)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
