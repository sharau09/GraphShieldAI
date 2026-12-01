"""GraphShield AI prediction service.

The model is loaded on first use so importing the FastAPI app does not fail
when the model artifact has not yet been trained or copied into place.
"""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "outputs" / "models" / "xgboost.pkl"
FEATURE_COLUMNS = [
    "type", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest", "sender_degree",
    "sender_in_degree", "sender_out_degree", "sender_pagerank",
    "sender_betweenness", "sender_clustering",
]
_model = None


def load_model():
    """Load the trained pipeline from the repository, independent of cwd."""
    global _model
    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Run the training pipeline with the PaySim dataset first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_transaction(transaction, model=None):
    """Return a fraud probability and risk band for one transaction."""
    model = model or load_model()
    missing = [column for column in FEATURE_COLUMNS if column not in transaction]
    if missing:
        raise ValueError(f"Missing model features: {missing}")

    row = pd.DataFrame(
        [{column: transaction[column] for column in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )
    probability = float(model.predict_proba(row)[0][1])
    prediction = int(probability >= 0.50)

    if probability >= 0.80:
        risk = "High"
    elif probability >= 0.50:
        risk = "Medium"
    else:
        risk = "Low"

    return {
        "prediction": prediction,
        "fraud_probability": round(probability, 4),
        "risk_level": risk,
    }
