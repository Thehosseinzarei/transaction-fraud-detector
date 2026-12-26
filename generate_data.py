"""Generate a reproducible synthetic card-transaction dataset.

The data is simulated, not real customer data. Fraud is rare (~0.9%) and
overlaps with legitimate behaviour on purpose: some large, late-night or
foreign transactions are legitimate, and some fraud is small and ordinary.
That overlap is what makes the classification problem realistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
N_TRANSACTIONS = 60_000
FRAUD_RATE = 0.009

CATEGORIES = ["groceries", "fuel", "restaurant", "retail", "travel",
              "electronics", "online_services", "cash_withdrawal"]
CHANNELS = ["pos", "online", "atm", "mobile"]


def generate(n: int = N_TRANSACTIONS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < FRAUD_RATE

    # Amount: legitimate spending is log-normal around ~45; fraud skews
    # higher but with a long overlap (card-testing small amounts included).
    amount = np.where(
        is_fraud,
        rng.lognormal(mean=4.6, sigma=1.0, size=n),
        rng.lognormal(mean=3.8, sigma=0.9, size=n),
    )
    small_test = is_fraud & (rng.random(n) < 0.15)
    amount[small_test] = rng.uniform(0.5, 5.0, small_test.sum())

    # Hour of day: legitimate peaks in daytime, fraud is flatter / nocturnal.
    hour = np.where(
        is_fraud,
        rng.integers(0, 24, n),
        np.clip(rng.normal(14, 4.5, n), 0, 23).astype(int),
    )

    category = rng.choice(CATEGORIES, n, p=[.24, .10, .14, .20, .06, .08, .12, .06])
    fraud_cat = rng.choice(CATEGORIES, n, p=[.04, .04, .05, .22, .14, .26, .20, .05])
    category = np.where(is_fraud, fraud_cat, category)

    channel = rng.choice(CHANNELS, n, p=[.55, .25, .08, .12])
    fraud_channel = rng.choice(CHANNELS, n, p=[.20, .55, .10, .15])
    channel = np.where(is_fraud, fraud_channel, channel)

    df = pd.DataFrame({
        "transaction_id": np.arange(1, n + 1),
        "customer_id": rng.integers(1, 2001, n),
        "amount": np.round(amount, 2),
        "hour": hour.astype(int),
        "merchant_category": category,
        "channel": channel,
        # Behavioural signals a real-time scoring system would compute.
        "distance_from_home_km": np.round(np.where(
            is_fraud, rng.exponential(90, n), rng.exponential(25, n)), 1),
        "minutes_since_last_txn": np.round(np.where(
            is_fraud, rng.exponential(140, n), rng.exponential(450, n)), 1),
        "txns_last_hour": np.where(
            is_fraud, rng.poisson(2.0, n), rng.poisson(0.7, n)),
        "is_foreign": (rng.random(n) < np.where(is_fraud, 0.26, 0.08)).astype(int),
        "new_device": (rng.random(n) < np.where(is_fraud, 0.32, 0.10)).astype(int),
        "amount_vs_customer_avg": np.round(np.where(
            is_fraud, rng.lognormal(0.65, 0.85, n), rng.lognormal(0.0, 0.65, n)), 2),
        "is_fraud": is_fraud.astype(int),
    })
    return df


if __name__ == "__main__":
    data = generate()
    data.to_csv("data/transactions.csv", index=False)
    print(f"rows={len(data)} fraud={data.is_fraud.sum()} "
          f"({data.is_fraud.mean():.2%}) -> data/transactions.csv")
