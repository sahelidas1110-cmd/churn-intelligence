# Customer Churn Prediction & Retention Intelligence System

An end-to-end Machine Learning and Deep Learning application that predicts customer churn probability and supports proactive customer retention decisions.

<p align="center">
  <a href="https://churn-streamlit-kuf4.onrender.com">Live Application</a> |
  <a href="https://churn-api-amre.onrender.com/docs">API Documentation</a> |
  <a href="https://github.com/sahelidas1110-cmd/churn-intelligence">GitHub Repository</a>
</p>

---

## 1. Project Overview

Customer churn is a significant challenge for subscription-based businesses. Identifying customers who are likely to discontinue a service enables businesses to take proactive retention measures.

This project develops a Customer Churn Prediction & Retention Intelligence System using the IBM Telco Customer Churn dataset.

The application predicts customer churn probability using a trained Artificial Neural Network (ANN) and provides customer-level predictions through a FastAPI backend and Streamlit frontend.

### Key capabilities

- Customer churn prediction and probability estimation.
- Exploratory Data Analysis and feature engineering.
- Comparison of traditional Machine Learning and Deep Learning models.
- Class imbalance handling.
- Classification threshold optimization.
- Model explainability using SHAP.
- REST API development with FastAPI.
- Interactive business-facing application with Streamlit.
- Docker containerization.
- Cloud deployment using Render.

**Selected model:** Class-Weighted Artificial Neural Network.

## 2. Business Objectives

The primary objectives are:

1. Identify customers at risk of leaving.
2. Estimate individual customer churn probability.
3. Reduce missed churners by prioritizing recall.
4. Understand important factors influencing model predictions.
5. Support retention teams with actionable customer risk information.
6. Provide an accessible interface for generating customer predictions.

## 3. Dataset

**Dataset:** IBM Telco Customer Churn

**Original file:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

| Attribute | Description |
|---|---|
| Customer records | 7,043 |
| Total columns | 21 |
| Predictor columns | 19 |
| Target column | Churn |
| Identifier | customerID |
| Numerical predictors | 3 |
| Categorical predictors | 16 |

### Target distribution

| Class | Records | Percentage |
|---|---:|---:|
| No churn | 5,174 | 73.46% |
| Churn | 1,869 | 26.54% |

The dataset has an imbalanced target distribution, making recall, F1-score, and Precision-Recall AUC important evaluation metrics.

## 4. Exploratory Data Analysis

The initial analysis examined customer demographics, service subscriptions, contract information, billing patterns, and churn distribution.

### Important observations

- Month-to-month contracts showed a churn rate of approximately 42.71%.
- One-year contracts showed a churn rate of approximately 11.27%.
- Two-year contracts showed a churn rate of approximately 2.83%.
- Electronic check users showed a churn rate of approximately 45.29%.
- Fiber optic customers showed a churn rate of approximately 41.89%.
- Customers who churned had lower average tenure than customers who remained.

These observations helped guide subsequent feature analysis and model evaluation.

## 5. Feature Engineering and Preprocessing

The preprocessing pipeline included:

- Removing the customer identifier from model inputs.
- Converting `TotalCharges` into a numeric column.
- Handling 11 missing `TotalCharges` values.
- Encoding the target:
  - No = 0
  - Yes = 1
- Converting `SeniorCitizen` into a categorical feature.
- Applying stratified train-test splitting.
- Scaling numerical features.
- One-hot encoding categorical features.

### Preprocessing configuration

| Feature type | Transformation |
|---|---|
| Numerical | StandardScaler |
| Categorical | OneHotEncoder |
| Missing numerical values | SimpleImputer |
| Unknown categorical values | `handle_unknown="ignore"` |

The preprocessing pipeline was fitted on training data only to prevent data leakage.

The final transformation produced **46 features**.

## 6. Model Development

Four candidate models were evaluated:

1. Class-Weighted Logistic Regression
2. Class-Weighted XGBoost
3. Baseline Artificial Neural Network
4. Class-Weighted Artificial Neural Network

### ANN architecture

```text
Input Layer: 46 features
       |
Dense Layer: 64 neurons (ReLU)
       |
Dense Layer: 32 neurons (ReLU)
       |
Output Layer: 1 neuron (Sigmoid)
```

Total trainable parameters: 5,121.

Class weighting was used to give greater importance to the minority churn class.

Early stopping was applied during ANN training.

## 7. Model Evaluation

The dataset was divided into training and test sets using stratified sampling.

- Training data: 80%
- Test data: 20%
- Random state: 42

A separate validation split was used for classification threshold selection. The selected thresholds were frozen before final test evaluation.

### Evaluation metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC (Average Precision)

### Final test-set comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Weighted Logistic Regression | 0.7601 | 0.5353 | 0.7299 | 0.6176 | 0.8422 | 0.6321 |
| Weighted XGBoost | 0.7708 | 0.5501 | 0.7487 | 0.6342 | 0.8441 | 0.6558 |
| Baseline ANN | 0.7700 | 0.5546 | 0.6791 | 0.6106 | 0.8439 | 0.6417 |
| **Class-Weighted ANN** | **0.7672** | **0.5432** | **0.7727** | **0.6380** | **0.8364** | **0.6374** |

### Final model selection

The Class-Weighted ANN was selected as the preferred prediction model.

Reasons:

- Highest test recall: **77.27%**.
- Highest test F1-score: **0.6380**.
- Lowest number of false negatives: **85**.
- Strong balance between identifying churners and limiting missed churn cases.

Weighted XGBoost remained a strong alternative, achieving the highest ROC-AUC and PR-AUC among the evaluated models.

### Selected classification threshold

```text
0.51655513
```

A customer is classified as likely to churn when the predicted probability meets or exceeds this threshold.

## 8. Business Impact Analysis

An illustrative business-cost analysis was conducted to compare the models.

### Assumptions

- Retention outreach cost per flagged customer: ₹500.
- Estimated cost of a missed churner: ₹10,000.

| Model | False Positives | False Negatives | Flagged Customers | Illustrative Cost |
|---|---:|---:|---:|---:|
| Weighted Logistic Regression | 237 | 101 | 510 | ₹12,65,000 |
| Weighted XGBoost | 229 | 94 | 509 | ₹11,94,500 |
| Baseline ANN | 204 | 120 | 458 | ₹14,29,000 |
| **Class-Weighted ANN** | **243** | **85** | **532** | **₹11,16,000** |

The Class-Weighted ANN produced the lowest illustrative cost under these assumptions.

**Note:** These figures are hypothetical analytical estimates, not measured business savings or actual retention campaign ROI. They do not account for campaign success rates or actual customer lifetime value.

## 9. Model Explainability with SHAP

SHAP was used to understand feature contributions in the XGBoost model.

Important global features included:

- Contract: Month-to-month
- Tenure
- Monthly charges
- Online security
- Internet service: Fiber optic
- Technical support
- Payment method: Electronic check
- Contract: One year
- Total charges
- Multiple lines

SHAP explanations describe model behaviour and feature contributions. They should not be interpreted as proof of causal relationships.

**Note:** SHAP analysis was performed on XGBoost as part of model explainability and comparison. The deployed prediction model is the Class-Weighted ANN.

## 10. Application Architecture

The application uses a modular architecture with separate frontend and backend services.

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B -->|HTTP Request| C[FastAPI Backend]
    C --> D[Pydantic Validation]
    D --> E[Prediction Module]
    E --> F[Preprocessing Pipeline]
    F --> G[Trained Class-Weighted ANN]
    G --> H[Churn Probability]
    H --> I[Classification Threshold]
    I --> J[Prediction Response]
    J --> C
    C --> B
    B --> K[Prediction and Retention Recommendation]
```

### Backend

FastAPI handles:

- Request validation.
- Model artifact loading.
- Customer-level prediction.
- Batch prediction.
- Health monitoring.

### Frontend

Streamlit provides:

- Customer information input.
- Churn probability.
- Predicted churn classification.
- Risk information.
- Retention recommendations.

The frontend communicates with the backend through HTTP requests rather than loading the trained model directly.

## 11. REST API

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health check |
| POST | `/predict` | Single customer prediction |
| POST | `/predict/batch` | Batch customer predictions |
| GET | `/docs` | Interactive Swagger documentation |

### Example prediction response

```json
{
  "predictions": [
    {
      "churn_probability": 0.6219,
      "predicted_churn": "Yes"
    }
  ]
}
```

Incoming customer information is validated using Pydantic schemas.

## 12. Docker Containerization

Docker was used to package the application and its dependencies into a reproducible environment.

The project uses a shared Docker image with environment-based startup configuration.

Two containers are used locally:

| Container | Responsibility | Port |
|---|---|---:|
| churn-api | FastAPI backend | 8000 |
| churn-streamlit | Streamlit frontend | 8501 |

Both containers communicate through a Docker network.

### Build the Docker image

```bash
docker build -t churn-intelligence:latest .
```

### Create a Docker network

```bash
docker network create churn-network
```

### Run the API container

```bash
docker run -d \
  --name churn-api \
  --network churn-network \
  -e SERVICE_TYPE=api \
  -e PORT=8000 \
  -p 8000:8000 \
  churn-intelligence:latest
```

### Run the Streamlit container

```bash
docker run -d \
  --name churn-streamlit \
  --network churn-network \
  -e SERVICE_TYPE=streamlit \
  -e PORT=8501 \
  -e API_URL=http://churn-api:8000 \
  -p 8501:8501 \
  churn-intelligence:latest
```

### Local application URLs

- Streamlit: `http://localhost:8501`
- FastAPI: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`

## 13. Cloud Deployment

The application was deployed on Render using the Docker runtime.

Two independent web services were configured:

| Service | Responsibility |
|---|---|
| churn-api | FastAPI backend |
| churn-streamlit | Streamlit frontend |

### Live application

**Streamlit Frontend**

https://churn-streamlit-kuf4.onrender.com

**FastAPI Backend**

https://churn-api-amre.onrender.com

**API Documentation**

https://churn-api-amre.onrender.com/docs

Both services were tested successfully, including an end-to-end customer prediction through the public application.

Note: Render free instances may spin down after inactivity, so initial requests can take longer while services restart.

## 14. Testing and Code Quality

The project includes unit tests for the prediction module.

Test coverage includes:

- Empty input validation.
- Missing feature validation.
- Unexpected feature validation.
- Invalid classification thresholds.
- Invalid input types.
- Positive churn predictions.
- Negative churn predictions.

### Run tests

```bash
uv run pytest -v
```

Latest recorded result:

```text
10 passed
```

### Ruff checks

```bash
uv run ruff check .
uv run ruff format --check .
```

Both linting and formatting checks passed.

## 15. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow, Keras |
| Explainability | SHAP |
| Imbalanced Data | Class Weighting |
| API Development | FastAPI, Pydantic |
| Frontend | Streamlit |
| Model Persistence | Joblib, Keras |
| Testing | Pytest |
| Code Quality | Ruff |
| Dependency Management | uv |
| Containerization | Docker |
| Version Control | Git, GitHub |
| Cloud Deployment | Render |

## 16. Project Structure

```text
churn-intelligence/
│
├── artifacts/
│   └── models/
│       ├── preprocessor.joblib
│       ├── class_weighted_ann.keras
│       └── classification_threshold.json
│
├── data/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_feature_engineering_preprocessing.ipynb
│   └── 03_model_training_evaluation.ipynb
│
├── src/
│   └── churn_intelligence/
│       ├── api/
│       │   ├── main.py
│       │   └── schemas.py
│       ├── config/
│       ├── data/
│       │   └── preprocessing.py
│       ├── evaluation/
│       ├── explainability/
│       ├── features/
│       │   └── preprocessing.py
│       ├── models/
│       │   └── predictor.py
│       └── pipelines/
│
├── tests/
│   └── unit/
│       └── test_predictor.py
│
├── api/
│   └── __init__.py
│
├── app.py
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── requirements.md
└── README.md
```

## 17. Local Setup

### Prerequisites

- Python 3.12+
- uv
- Git
- Docker (optional, for containerized execution)

### Clone the repository

```bash
git clone https://github.com/sahelidas1110-cmd/churn-intelligence.git

cd churn-intelligence
```

### Install dependencies

```bash
uv sync
```

### Start the FastAPI backend

```bash
uv run uvicorn churn_intelligence.api.main:app --reload
```

### Start the Streamlit frontend

Open another terminal:

```bash
uv run streamlit run app.py
```

By default, the frontend connects to:

```text
http://127.0.0.1:8000
```

To use another backend address, configure the `API_URL` environment variable.

## 18. Limitations and Future Improvements

Potential future improvements include:

- Evaluate additional models and calibration methods.
- Monitor prediction performance and data drift.
- Validate retention recommendations using real campaign outcomes.
- Introduce automated model retraining workflows.
- Add customer-level prediction history.
- Develop batch scoring and reporting capabilities.
- Evaluate the system on more recent and representative customer data.

## 19. Key Learning Outcomes

This project provided practical experience in:

- End-to-end machine learning project development.
- Exploratory data analysis and feature engineering.
- Handling imbalanced classification problems.
- Comparing traditional ML and deep learning models.
- Classification threshold selection.
- Model explainability using SHAP.
- Building prediction APIs with FastAPI.
- Developing business-oriented interfaces with Streamlit.
- Writing unit tests and maintaining code quality.
- Docker containerization and cloud deployment.
- Translating model evaluation into business-oriented analysis.

---
