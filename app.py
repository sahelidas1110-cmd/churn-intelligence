import os

import httpx
import streamlit as st

# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
)

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

st.title("📊 Customer Churn Prediction & Retention Intelligence")
st.write("Predict customer churn risk using the trained machine learning model.")


# --------------------------------------------------
# 2. Customer Input Form
# --------------------------------------------------

st.subheader("Customer Information")

with st.form("customer_prediction_form"):
    st.markdown("### Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            options=["Female", "Male"],
        )

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            options=["0", "1"],
            format_func=lambda value: "Yes" if value == "1" else "No",
        )

    with col3:
        partner = st.selectbox(
            "Does the customer have a partner?",
            options=["Yes", "No"],
        )

    dependents = st.selectbox(
        "Does the customer have dependents?",
        options=["Yes", "No"],
    )

    st.markdown("### Account Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12,
            step=1,
        )

    with col2:
        contract = st.selectbox(
            "Contract",
            options=[
                "Month-to-month",
                "One year",
                "Two year",
            ],
        )

    with col3:
        paperless_billing = st.selectbox(
            "Paperless Billing",
            options=["Yes", "No"],
        )

    payment_method = st.selectbox(
        "Payment Method",
        options=[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

    st.markdown("### Service Information")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            options=["Yes", "No"],
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            options=[
                "Yes",
                "No",
                "No phone service",
            ],
        )

        internet_service = st.selectbox(
            "Internet Service",
            options=[
                "DSL",
                "Fiber optic",
                "No",
            ],
        )

        online_security = st.selectbox(
            "Online Security",
            options=[
                "Yes",
                "No",
                "No internet service",
            ],
        )

        online_backup = st.selectbox(
            "Online Backup",
            options=[
                "Yes",
                "No",
                "No internet service",
            ],
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            options=[
                "Yes",
                "No",
                "No internet service",
            ],
        )

        tech_support = st.selectbox(
            "Tech Support",
            options=[
                "Yes",
                "No",
                "No internet service",
            ],
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            options=[
                "Yes",
                "No",
                "No internet service",
            ],
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            options=[
                "Yes",
                "No",
                "No internet service",
            ],
        )

    st.markdown("### Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0,
        )

    with col2:
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0,
            step=1.0,
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True,
    )


# --------------------------------------------------
# 3. Prepare Customer Data and Call FastAPI
# --------------------------------------------------

if submitted:
    customer_payload = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    try:
        with st.spinner("Analyzing customer churn risk..."):
            response = httpx.post(
                f"{API_URL}/predict",
                json=customer_payload,
                timeout=30.0,
            )

            response.raise_for_status()

            result = response.json()

        # --------------------------------------------------
        # 4. Display Prediction Results
        # --------------------------------------------------

        prediction = result["predictions"][0]

        churn_probability = prediction["churn_probability"]
        predicted_churn = prediction["predicted_churn"]

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Churn Probability",
                value=f"{churn_probability:.2%}",
            )

        with col2:
            st.metric(
                label="Predicted Churn",
                value=predicted_churn,
            )

        st.caption("Customer Churn Risk Level")
        st.caption(
            f"Estimated likelihood of churn: {churn_probability:.1%}"
        )

        if predicted_churn == "Yes":
            st.warning(
                "This customer is identified as being at risk of churn."
            )

            st.subheader("Recommended Retention Action")

            st.info(
                "Consider prioritizing this customer for a retention review. "
                "Explore personalized offers, proactive customer support, "
                "or suitable contract options."
            )

        else:
            st.success(
                "This customer is predicted not to churn."
            )

            st.subheader("Recommended Customer Strategy")

            st.info(
                "Continue regular customer engagement, monitor satisfaction, "
                "and maintain service quality."
            )

            st.caption(
                "Note: Predictions are estimates generated by a deep learning "
                "model and should support, not replace, business judgment."
            )

    except httpx.HTTPStatusError as error:
        st.error(f"API returned an error: {error.response.status_code}")
        st.code(error.response.text)

    except httpx.RequestError:
        st.error(
            "Unable to connect to the FastAPI backend. "
            "Please check whether the API server is running."
        )

    except (KeyError, IndexError, ValueError):
        st.error("The API returned an unexpected prediction response.")
