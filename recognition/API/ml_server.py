from __future__ import annotations

"""
Lightweight FastAPI server for model inference.

This server is intentionally simple:
- load the current saved model/scaler artifacts
- accept flattened pixel arrays
- run scaling + prediction
- return the predicted class index

This is useful as a local inference endpoint for app experiments,
including the stroke-based game mode.
"""

from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from recognition.core.config import get_default_config

# Build a project-aware config so artifact paths do not depend on the
# caller's working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CFG = get_default_config(PROJECT_ROOT)

app = FastAPI(
    title="Handwriting Recognition API",
    version="1.0.0",
)


class ImagePayload(BaseModel):
    """
    Request body for prediction.

    Attributes:
        pixels:
            Flattened numeric feature vector already prepared by the caller.
    """
    pixels: list[float]


def load_artifacts():
    """
    Load the current model and scaler from the configured artifact paths.

    Returns:
        (model, scaler) if both artifacts are available, otherwise (None, None).
    """
    if CFG.current_model_path.exists() and CFG.current_scaler_path.exists():
        model = joblib.load(CFG.current_model_path)
        scaler = joblib.load(CFG.current_scaler_path)
        return model, scaler

    return None, None


# Load once at startup for a simple local-serving pattern.
model, scaler = load_artifacts()


@app.get("/")
def health_check():
    """
    Basic health endpoint for checking server availability.
    """
    return {
        "status": "online",
        "model_loaded": model is not None and scaler is not None,
        "model_path": str(CFG.current_model_path),
        "scaler_path": str(CFG.current_scaler_path),
    }


@app.post("/predict")
def predict_digit(payload: ImagePayload):
    """
    Predict a class index from a flattened feature vector.

    This endpoint assumes the caller already prepared features in the same
    shape expected by the trained model.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Machine learning weights are missing on the server.",
        )

    try:
        raw_data = np.array(payload.pixels, dtype=np.float32).reshape(1, -1)
        scaled_data = scaler.transform(raw_data)

        prediction = model.predict(scaled_data)[0]
        probs = model.predict_proba(scaled_data)[0]
        confidence = float(np.max(probs))

        return {
            "predicted_digit": int(prediction),
            "confidence": confidence,
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)