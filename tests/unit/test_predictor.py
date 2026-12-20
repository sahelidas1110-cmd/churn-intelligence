import numpy as np
import pandas as pd
import pytest

from churn_intelligence.models.predictor import predict_churn


@pytest.fixture
def required_features():
    return [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
    ]


@pytest.fixture
def mock_preprocessor(required_features):
    class MockPreprocessor:
        feature_names_in_ = np.array(required_features)

    return MockPreprocessor()


def test_predict_churn_rejects_empty_dataframe(mock_preprocessor):
    customer_data = pd.DataFrame()

    with pytest.raises(ValueError, match="cannot be empty"):
        predict_churn(customer_data, mock_preprocessor, None, 0.5)


def test_predict_churn_rejects_missing_features(
    required_features,
    mock_preprocessor,
):
    customer_data = pd.DataFrame([{feature: 0 for feature in required_features[:-1]}])

    with pytest.raises(ValueError, match="Missing required customer features"):
        predict_churn(customer_data, mock_preprocessor, None, 0.5)


def test_predict_churn_rejects_unexpected_features(
    required_features,
    mock_preprocessor,
):
    customer_data = pd.DataFrame([{feature: 0 for feature in required_features}])
    customer_data["unexpected_column"] = 1

    with pytest.raises(ValueError, match="Unexpected customer features"):
        predict_churn(customer_data, mock_preprocessor, None, 0.5)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf])
def test_predict_churn_rejects_invalid_threshold(
    required_features,
    mock_preprocessor,
    threshold,
):
    customer_data = pd.DataFrame([{feature: 0 for feature in required_features}])

    with pytest.raises(ValueError, match="threshold must be"):
        predict_churn(
            customer_data,
            mock_preprocessor,
            None,
            threshold,
        )


def test_predict_churn_rejects_non_dataframe_input(mock_preprocessor):
    customer_data = {"tenure": 5}

    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        predict_churn(customer_data, mock_preprocessor, None, 0.5)


def test_predict_churn_returns_correct_prediction(
    required_features,
    mock_preprocessor,
):
    class MockPreprocessor:
        feature_names_in_ = np.array(required_features)

        def transform(self, customer_data):
            return np.zeros((len(customer_data), 46))

    class MockModel:
        def predict(self, transformed_data, verbose=0):
            return np.array([[0.8]])

    customer_data = pd.DataFrame([{feature: 0 for feature in required_features}])

    result = predict_churn(
        customer_data,
        MockPreprocessor(),
        MockModel(),
        0.51655513,
    )

    assert result["predictions"][0]["churn_probability"] == pytest.approx(0.8)
    assert result["predictions"][0]["predicted_churn"] == "Yes"


def test_predict_churn_returns_no_for_probability_below_threshold(
    required_features,
):
    class MockPreprocessor:
        feature_names_in_ = np.array(required_features)

        def transform(self, customer_data):
            return np.zeros((len(customer_data), 46))

    class MockModel:
        def predict(self, transformed_data, verbose=0):
            return np.array([[0.2]])

    customer_data = pd.DataFrame([{feature: 0 for feature in required_features}])

    result = predict_churn(
        customer_data,
        MockPreprocessor(),
        MockModel(),
        0.51655513,
    )

    assert result["predictions"][0]["churn_probability"] == pytest.approx(0.2)
    assert result["predictions"][0]["predicted_churn"] == "No"
