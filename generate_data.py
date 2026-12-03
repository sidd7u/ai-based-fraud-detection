"""Create a clearly-labelled synthetic digital-payment dataset for learning."""
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_ROWS = 8000

def main():
    rng = np.random.default_rng(RANDOM_SEED)

    amount = np.round(rng.lognormal(mean=5.0, sigma=1.0, size=N_ROWS), 2)
    hour = rng.integers(0, 24, size=N_ROWS)
    transactions_last_24h = rng.poisson(lam=3.0, size=N_ROWS)
    distance_from_usual_km = np.round(rng.exponential(scale=12, size=N_ROWS), 2)
    is_new_device = rng.binomial(1, 0.12, size=N_ROWS)
    merchant_risk_score = np.round(rng.uniform(0, 1, size=N_ROWS), 2)

    # Teaching-only rule to create labels. This is NOT a real banking fraud model.
    risk = (
        (amount > 15000).astype(int)
        + ((hour <= 4) | (hour >= 23)).astype(int)
        + (transactions_last_24h >= 6).astype(int)
        + (distance_from_usual_km > 30).astype(int)
        + is_new_device
        + (merchant_risk_score > 0.7).astype(int)
    )
    # A simple synthetic labelling rule: two or more risk signals mark a
    # transaction as suspicious. A small amount of label noise makes the
    # exercise less perfectly separable, as real data usually is.
    is_fraud = (risk >= 2).astype(int)
    flip_labels = rng.random(N_ROWS) < 0.03
    is_fraud = np.where(flip_labels, 1 - is_fraud, is_fraud)

    df = pd.DataFrame({
        "amount": amount,
        "hour": hour,
        "transactions_last_24h": transactions_last_24h,
        "distance_from_usual_km": distance_from_usual_km,
        "is_new_device": is_new_device,
        "merchant_risk_score": merchant_risk_score,
        "is_fraud": is_fraud,
    })

    output = Path("data/transactions.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Saved {len(df):,} synthetic transactions to {output}")
    print("Fraud rate:", f"{df['is_fraud'].mean() * 100:.2f}%")
    print("NOTE: This dataset is synthetic and intended only for education/demo use.")

if __name__ == "__main__":
    main()
