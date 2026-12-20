from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI

from churn_intelligence.api.schemas import (
    BatchPredictionRequest,
    CustomerInput,
    PredictionResponse,
)
from churn_intelligence.models.predictor import (
    load_model_artifacts,
    predict_churn,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts when the API starts."""

    preprocessor, model, threshold = load_model_artifacts()

    app.state.preprocessor = preprocessor
    app.state.model = model
    app.state.threshold = threshold

    yield


app = FastAPI(
    title="Customer Churn Prediction & Retention Intelligence API",
    description=(
        "API for predicting customer churn using a trained Artificial Neural Network."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Check whether the API is running."""

    return {
        "status": "healthy",
        "message": "Customer Churn Prediction API is running.",
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict_customer_churn(
    customer: CustomerInput,
):
    """Predict churn for a customer."""

    customer_df = pd.DataFrame([customer.model_dump()])

    result = predict_churn(
        customer_data=customer_df,
        preprocessor=app.state.preprocessor,
        model=app.state.model,
        threshold=app.state.threshold,
    )

    return result


@app.post(
    "/predict/batch",
    response_model=PredictionResponse,
)
def predict_customer_churn_batch(
    request: BatchPredictionRequest,
):
    """Predict churn for multiple customers."""

    customer_df = pd.DataFrame(
        [customer.model_dump() for customer in request.customers]
    )

    result = predict_churn(
        customer_data=customer_df,
        preprocessor=app.state.preprocessor,
        model=app.state.model,
        threshold=app.state.threshold,
    )

    return result
