
import streamlit as st
import pandas as pd
import joblib


model = joblib.load('loan_model.pkl')


st.title("Loan Approval Prediction")

st.write("Enter applicant details below:")


income = st.number_input(
    "Annual Income (₹)",
    min_value=0,
    max_value=100000000,
    value=50000,
    step=5000
)


credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=650
)


loan_amount = st.number_input(
    "Loan Amount (₹)",
    min_value=0,
    max_value=100000000,
    value=1000000,
    step=50000
)


if st.button("Predict Loan Approval"):

    input_data = pd.DataFrame({
        'Income': [income],
        'Credit_Score': [credit_score],
        'Loan_Amount': [loan_amount]
    })

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success("Loan Approved (Model Prediction)")
    else:
        st.error("Loan Not Approved (Model Prediction)")

    st.write(
        "Estimated approval probability:",
        f"{probability[1] * 100:.2f}%"
    )

st.caption(
    "Educational demonstration only. "
    "This prediction is not a real loan decision."
)
