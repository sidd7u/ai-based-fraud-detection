"""Train and evaluate a Random Forest model."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/transactions.csv")
MODEL_DIR = Path("models")
FEATURES = [
    "amount",
    "hour",
    "transactions_last_24h",
    "distance_from_usual_km",
    "is_new_device",
    "merchant_risk_score",
]
TARGET = "is_fraud"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset not found. Run: python generate_data.py")

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision_fraud": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall_fraud": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, target_names=["Legitimate", "Fraud"],
            output_dict=True, zero_division=0
        ),
        "test_rows": int(len(y_test)),
        "fraud_rows_in_dataset": int(y.sum()),
        "total_rows": int(len(df)),
        "dataset_type": "synthetic",
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_DIR / "fraud_model.joblib")
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Model saved to models/fraud_model.joblib")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print("\nImportant: these metrics are from synthetic data, not real-world performance.")

if __name__ == "__main__":
    main()
