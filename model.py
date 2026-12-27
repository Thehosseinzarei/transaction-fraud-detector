"""Fraud models implemented from scratch with NumPy (no scikit-learn).

Two approaches are compared honestly:
1. A hand-written rule score, the kind of baseline a financial-services
   operations team might start with.
2. Logistic regression trained by full-batch gradient descent with
   class weighting, because plain accuracy is meaningless when fraud
   is under 1% of transactions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["amount", "hour", "distance_from_home_km", "minutes_since_last_txn",
           "txns_last_hour", "is_foreign", "new_device",
           "amount_vs_customer_avg"]
CATEGORICAL = ["merchant_category", "channel"]


def build_features(df: pd.DataFrame, columns: list[str] | None = None):
    """Log-transform skewed fields, add night flag, one-hot encode."""
    x = pd.DataFrame(index=df.index)
    x["log_amount"] = np.log1p(df["amount"])
    x["hour"] = df["hour"]
    x["is_night"] = ((df["hour"] < 6) | (df["hour"] > 22)).astype(int)
    x["log_distance"] = np.log1p(df["distance_from_home_km"])
    x["log_minutes_since_last"] = np.log1p(df["minutes_since_last_txn"])
    x["txns_last_hour"] = df["txns_last_hour"]
    x["is_foreign"] = df["is_foreign"]
    x["new_device"] = df["new_device"]
    x["log_amount_vs_avg"] = np.log1p(df["amount_vs_customer_avg"])
    x = pd.concat([x, pd.get_dummies(df[CATEGORICAL], dtype=float)], axis=1)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0.0)
    return x.astype(float)


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Transparent additive rule score in [0, 1] (baseline)."""
    score = (
        0.25 * (df["amount_vs_customer_avg"] > 3)
        + 0.20 * (df["is_foreign"] == 1)
        + 0.15 * (df["new_device"] == 1)
        + 0.15 * (df["txns_last_hour"] >= 3)
        + 0.10 * (df["distance_from_home_km"] > 100)
        + 0.10 * ((df["hour"] < 6) | (df["hour"] > 22))
        + 0.05 * (df["minutes_since_last_txn"] < 10)
    )
    return np.asarray(score, dtype=float)


class LogisticRegressionGD:
    """Logistic regression by gradient descent, with class weights."""

    def __init__(self, lr: float = 0.1, epochs: int = 800,
                 l2: float = 1e-4, pos_weight: float | None = None):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.pos_weight = pos_weight

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.mean_, self.std_ = x.mean(axis=0), x.std(axis=0) + 1e-9
        xs = (x - self.mean_) / self.std_
        pos = self.pos_weight or (len(y) - y.sum()) / max(y.sum(), 1)
        w_sample = np.where(y == 1, pos, 1.0)
        w_sample = w_sample / w_sample.mean()
        self.w_ = np.zeros(x.shape[1])
        self.b_ = 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            p = self._sigmoid(xs @ self.w_ + self.b_)
            err = (p - y) * w_sample
            grad_w = xs.T @ err / len(y) + self.l2 * self.w_
            grad_b = err.mean()
            self.w_ -= self.lr * grad_w
            self.b_ -= self.lr * grad_b
            eps = 1e-12
            loss = -np.average(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps),
                               weights=w_sample)
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xs = (x - self.mean_) / self.std_
        return self._sigmoid(xs @ self.w_ + self.b_)


def metrics_at(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": round(float(threshold), 4), "tp": tp, "fp": fp,
            "fn": fn, "tn": tn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4),
            "alerts": tp + fp}


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney formulation of ROC-AUC, ties counted as 0.5.

    Undefined when only one class is present (there is no positive /
    negative pair to rank), so that case raises instead of returning
    a silent NaN that could flow into a report.
    """
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("ROC-AUC needs both positive and negative examples.")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s = pd.Series(score)
    ranks = s.rank(method="average").to_numpy()
    pos, neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    if y.sum() == 0:
        raise ValueError("Average precision needs at least one positive example.")
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y_sorted).sum() / y.sum())


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold maximising F1 (call this on validation data only)."""
    candidates = np.unique(np.quantile(score, np.linspace(0.80, 0.999, 200)))
    return float(max(candidates, key=lambda t: metrics_at(y, score, t)["f1"]))
