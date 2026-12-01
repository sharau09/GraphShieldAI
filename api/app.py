"""FastAPI application for GraphShield AI."""
from fastapi import FastAPI, HTTPException

from api.schemas import Transaction
from api.predict import MODEL_PATH, load_model, predict_transaction

app = FastAPI(
    title="GraphShield AI",
    version="1.0.0",
    description="Fraud detection using machine learning and graph features.",
)


@app.get("/")
def home():
    return {"message": "GraphShield AI API Running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_available": MODEL_PATH.is_file(),
    }


@app.post("/predict")
def predict(transaction: Transaction):
    try:
        # Load only when a prediction is requested, not during API startup.
        model = load_model()
        return predict_transaction(transaction.model_dump(), model=model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc
