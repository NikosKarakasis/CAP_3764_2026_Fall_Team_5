# Import FastAPI (main web framework) & HTTPException(return errors)
from fastapi import FastAPI, HTTPException
# Import HTMLResponse (return HTML from endpoints) and JSONResponse (return JSON from endpoints)
from fastapi.responses import HTMLResponse, JSONResponse
# Import BaseModel (defines data schemas for request bodies)
from pydantic import BaseModel
# Import List (type hint for lists of item)
from typing import List
# Load the trained model
import joblib

# Input schema + translation to the model's columns
from my_modules.app_input_converter import InputData, to_model_row

import numpy as np
import pandas as pd

from pathlib import Path


# Run the app: 
    # 1-Open a terminal
    # 2-Activate env (run in terminal: conda activate fastapi_streamlit)
    # 3-Set your working directory to the folder where you have main.py (run in terminal: cd your_path/)
    # 4-Execute main.py (run in terminal: uvicorn main:app --reload --port 8000)


# URL	What you'll see
# http://127.0.0.1:8000/	The welcome page
# http://127.0.0.1:8000/health	Confirms the model loaded
# http://127.0.0.1:8000/docs	An interactive page for testing the endpoints



# -------------------------------------------------
# 1- Configuration
# -------------------------------------------------
# Resolve paths relative to this file so it works from any working directory
ARTIFACTS_DIR = Path(__file__).resolve().parent / "notebooks"

# -------------------------------------------------
# 2-Load trained model
# -------------------------------------------------
model = joblib.load(ARTIFACTS_DIR / "model.pkl")
print("Model loaded successfully from model.pkl")


# Initialize the FastAPI app by creating the web API server and defining metadata that appears in /docs.
app = FastAPI(
    title="FastAPI + Streamlit + Bike Rentals Prediction",
    description="This API can do single predictions and batch predictions of bike rentals depending on features."
)


# -------------------------------------------------
# 3-Pydantic models (Define the data your API expects and returns)
# -------------------------------------------------
# InputData (the input schema) and to_model_row (InputData -> model columns)
# now live in my_modules/app_input_converter.py and are imported at the top.

# Output schema for each prediction in batch mode (each prediction will include the position in the input list and the predicted probability)
class BatchPredictionItem(BaseModel):
    index: int
    predicted_rentals: int

# Output schema for the whole batch (defines the shape of the full response for /batch_predict)
class BatchPredictionOut(BaseModel):
    predictions: List[BatchPredictionItem]


# -------------------------------------------------
# 4-Endpoints
# -------------------------------------------------
# a-Root endpoint (returns a simple HTML welcome page)
@app.get("/")
async def main():
    content = """
    <body>
    <h1>Welcome to the FastAPI Project</h1>
    <p>This API helps users predict bike rentals.</p>
    <p>Navigate to <code>/docs</code> to see the API documentation.</p>
    <body>
    """
    return HTMLResponse(content)


# b-Health check (useful for monitoring and debugging deployment)
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_type": type(model).__name__ if model else None
    }

# c-Single prediction endpoint
@app.post("/predict")
def predict(data: InputData):
    X = to_model_row(data)
    pred = model.predict(X)[0]
    return {"predicted_rentals": max(0, round(float(pred)))}


# d-Batch prediction endpoint
@app.post("/batch_predict", response_model=BatchPredictionOut)
def batch_predict(items: List[InputData]):
    if not items:
        raise HTTPException(status_code=400, detail="Empty input list")
    X = pd.concat([to_model_row(it) for it in items])
    preds = model.predict(X)

    return BatchPredictionOut(predictions=[
        BatchPredictionItem(index=i, predicted_rentals=max(0, round(float(p))))
        for i, p in enumerate(preds)
    ])