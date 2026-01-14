import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load model and scaler
@st.cache_resource
def load_artifacts():
    with open('final_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("Model or Scaler file not found. Please ensure 'final_model.pkl' and 'scaler.pkl' are in the same directory.")
    st.stop()

st.title("Melbourne House Price Prediction")
st.write("Enter the details below to estimate the house price.")

# User Inputs
st.subheader("Property Details")

# Bedrooms
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3, step=1)

# Distance to CBD
distance_cbd = st.number_input("Distance to CBD (km)", min_value=0.0, max_value=100.0, value=5.0, step=0.1)

# Sale Year
sale_year = st.number_input("Sale Year", min_value=2000, max_value=2030, value=2017, step=1)

# Suburb
suburb = st.selectbox("Suburb", ["Brunswick", "Glen Waverley", "South Yarra"])

# Property Type
property_type = st.selectbox("Property Type", ["House (h)", "Townhouse (t)", "Unit (u)"])

# Preprocessing
if st.button("Predict Price"):
    # Initialize input vector
    # Order: bedrooms, distance_cbd, sale_year, suburb_Glen Waverley, suburb_South Yarra, property_type_t, property_type_u
    
    # 1. Bedrooms
    # 2. Distance
    # 3. Year
    
    # 4 & 5. Suburb One-Hot Encoding
    suburb_Glen_Waverley = 1 if suburb == "Glen Waverley" else 0
    suburb_South_Yarra = 1 if suburb == "South Yarra" else 0
    # Brunswick is implicitly 0, 0
    
    # 6 & 7. Property Type One-Hot Encoding
    # Map selection to code
    # House (h) -> t=0, u=0
    # Townhouse (t) -> t=1, u=0
    # Unit (u) -> t=0, u=1
    
    property_type_code = property_type.split("(")[1][0] # 'h', 't', or 'u'
    
    property_type_t = 1 if property_type_code == 't' else 0
    property_type_u = 1 if property_type_code == 'u' else 0
    
    # Create feature array
    features = np.array([[
        bedrooms, 
        distance_cbd, 
        sale_year, 
        suburb_Glen_Waverley, 
        suburb_South_Yarra, 
        property_type_t, 
        property_type_u
    ]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = model.predict(features_scaled)
    
    # Display result
    st.success(f"Estimated Price: ${prediction[0]:,.2f} AUD")

st.markdown("---")
st.write("*Note: This model is trained on specific suburbs (Brunswick, Glen Waverley, South Yarra).*")
