import streamlit as st
import pandas as pd
from joblib import load
import numpy as np
# Load the trained Random Forest model
best_rfr = load('/python_scrip/capstone_project/mobile_price_model.pkl')


# Brand mapping (same jo training mein use hui)
brand_mapping = {
    'LG':0, 'I':1, 'Nokia':2, 'Samsung':3, 'POCO':4, 'Apple':5, 'OPPO':6, 'Other':7,
    'Easyfone':8, 'OnePlus':9, 'Kechaoda':10, 'InFocus':11, 'Blacear':12, 'Karbonn':13,
    'Micax':14, 'Snexian':15, 'Lava':16, 'Itel':17, 'Jivi':18, 'Redmi':19, 'Vivo':20,
    'MTR':21, 'Honor':22, 'Realme':23
}

st.title("Mobile Price Prediction")

# Inputs
ratings = st.number_input("Ratings")
ram = st.number_input("RAM")
rom = st.number_input("ROM")
mobile_size = st.number_input("Mobile Size")
primary_cam = st.number_input("Primary Cam")
selfie_cam = st.number_input("Selfie Cam")
battery = st.number_input("Battery Power")

# Brand dropdown (names only)
brand_name = st.selectbox("Select Brand", list(brand_mapping.keys()))

if st.button("Predict"):

    # Convert brand name → number
    brand_encoded = brand_mapping[brand_name]

    input_data = np.array([[ratings, ram, rom, mobile_size,
                            primary_cam, selfie_cam,
                            battery, brand_encoded]])

    prediction = best_rfr.predict(input_data)

    st.success(f"Predicted Price: {prediction[0]}")


