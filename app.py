import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
import os

# Load the saved model and scaler
# Check if the files exist before loading
if os.path.exists('churn_prediction_model.pkl'):
    model = pickle.load(open('churn_prediction_model.pkl', 'rb'))
else:
    st.error("Model file not found. Please upload 'churn_prediction_model.pkl'.")
    st.stop()

if os.path.exists('scaler.pkl'):
    scaler = pickle.load(open('scaler.pkl', 'rb'))
else:
    st.error("Scaler file not found. Please upload 'scaler.pkl'.")
    st.stop()

# Load the column names
if os.path.exists('X_columns.pkl'):
    with open('X_columns.pkl', 'rb') as f:
        X_columns = pickle.load(f)
else:
    st.error("Column names file not found. Please upload 'X_columns.pkl'.")
    st.stop()


st.title("Customer Churn Prediction")

st.write("Enter customer details to predict churn.")

# Create input fields for customer data
credit_score = st.number_input("Credit Score", min_value=350, max_value=850, value=650)
country = st.selectbox("Country", ['France', 'Spain', 'Germany'])
gender = st.selectbox("Gender", ['Female', 'Male'])
age = st.number_input("Age", min_value=18, max_value=92, value=40)
tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=5)
balance = st.number_input("Balance", value=0.00)
products_number = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
credit_card = st.selectbox("Has Credit Card", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
active_member = st.selectbox("Is Active Member", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
estimated_salary = st.number_input("Estimated Salary", value=50000.00)

# Create a dictionary from the input parameters
customer_data = {
    'credit_score': [credit_score],
    'country': [country],
    'gender': [gender],
    'age': [age],
    'tenure': [tenure],
    'balance': [balance],
    'products_number': [products_number],
    'credit_card': [credit_card],
    'active_member': [active_member],
    'estimated_salary': [estimated_salary]
}

# Create a pandas DataFrame
customer_df = pd.DataFrame(customer_data)

# Apply one-hot encoding (using the same columns as the training data)
customer_df = pd.get_dummies(customer_df, columns=['country', 'gender'], drop_first=True)

# Ensure all columns from the training data are present, adding missing ones with a default value of 0
for col in X_columns:
    if col not in customer_df.columns:
        customer_df[col] = 0

# Reorder columns to match the training data
customer_df = customer_df[X_columns]

# Standardize the features using the same scaler fitted on the training data
customer_scaled = scaler.transform(customer_df)


if st.button("Predict Churn"):
    # Make the prediction
    prediction = model.predict(customer_scaled)

    if prediction[0] == 1:
        st.write("Prediction: This customer is likely to churn.")
    else:
        st.write("Prediction: This customer is likely not to churn.")
