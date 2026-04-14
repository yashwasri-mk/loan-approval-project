import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl", "rb"))

st.title("Loan Approval Prediction System")

income = st.number_input("Monthly Income")
loan = st.number_input("Loan Amount")
term = st.number_input("Loan Term (months)")
credit = st.number_input("Credit Score")
interest = st.number_input("Interest Rate (%)")

def calculate_emi(P, r, n):
    r = r / (12 * 100)
    return (P * r * (1 + r)*n) / ((1 + r)*n - 1)

if st.button("Predict Loan Approval"):
    data = np.array([[income, loan, term, credit]])
    prediction = model.predict(data)

    emi = calculate_emi(loan, interest, term)

    if emi <= income * 0.6 and prediction == 1:
        result = "Approved"
    else:
        result = "Not Approved"

    st.write("EMI:", round(emi, 2))
    st.write("Result:", result)