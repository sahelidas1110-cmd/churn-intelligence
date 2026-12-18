# Customer Churn Prediction & Retention Intelligence System

## 1. Project Overview

The Customer Churn Prediction & Retention Intelligence System is an end-to-end Machine Learning application designed to predict customer churn and identify the factors contributing to customer attrition.

The system will help businesses proactively identify customers who are likely to discontinue their services and support data-driven customer retention decisions.

## 2. Business Problem

Customer churn directly affects business revenue and long-term growth.

Businesses often identify customer attrition only after customers discontinue their services.

The objective is to develop a predictive system that identifies customers at risk of churning before they leave.

## 3. Project Objectives

- Analyse historical customer data to understand churn behaviour.
- Identify important factors influencing customer churn.
- Develop Machine Learning classification models.
- Develop a Deep Learning model using an Artificial Neural Network.
- Predict individual customer churn probabilities.
- Identify high-risk customer segments.
- Explain model predictions using SHAP.
- Develop an interactive application for customer churn analysis.

## 4. Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** Kaggle

**Dataset characteristics:**
- Approximately 7,043 customer records.
- 21 original columns.
- Customer demographics.
- Subscription and service information.
- Contract and payment information.
- Monthly and total charges.
- Churn status.

**Target variable:** Churn (Yes/No).

## 5. Machine Learning Objectives

This project will address a binary classification problem.

Models to be evaluated:

- Logistic Regression
- Random Forest
- XGBoost

The models will be compared to identify the most suitable classification algorithm.

## 6. Deep Learning Objectives

Develop an Artificial Neural Network (ANN) using TensorFlow/Keras.

Evaluate its performance against traditional Machine Learning models.

## 7. Model Evaluation

Evaluation will consider:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

Special attention will be given to Recall and Precision because incorrectly missing a customer who is likely to churn can have business consequences.

## 8. Explainable AI

Use SHAP to understand:

- Global feature importance.
- Factors influencing customer churn.
- Individual customer-level predictions.
- Positive and negative contributions to churn probability.

## 9. Application Features

The final application will provide:

1. Customer churn prediction.
2. Individual customer churn probability.
3. Customer risk categorization.
4. Customer churn analytics dashboard.
5. Important churn indicators.
6. Model performance comparison.
7. SHAP-based prediction explanations.

## 10. Technology Stack

- Python 3.12
- Pandas and NumPy
- Matplotlib, Seaborn and Plotly
- Scikit-learn
- XGBoost
- imbalanced-learn
- TensorFlow/Keras
- SHAP
- FastAPI
- Streamlit
- Pytest
- Ruff
- Git and GitHub
- Render

## 11. Deployment Architecture

The application will use:

- FastAPI for backend prediction services.
- Streamlit for the interactive frontend.
- A serialized trained model for inference.
- Render for public deployment.

## 12. Project Scope

The project will focus on customer churn prediction, model evaluation, explainability and actionable customer retention insights.

It will not attempt to implement a complete CRM platform, automated marketing campaigns or real-time telecom infrastructure.

The emphasis will be on developing an understandable, modular and reproducible end-to-end Machine Learning application.

## 13. Expected Outcome

A publicly accessible Machine Learning application demonstrating the complete ML lifecycle:

**Data Understanding → EDA → Feature Engineering → Model Development → Evaluation → Explainability → Deployment**