import streamlit as st
import joblib
import pandas as pd

# load model
model = joblib.load("model.pkl")

st.title("🏠 House Price Prediction App")
st.write("Fill details below to predict house price")

# inputs
area = st.number_input("Area (sq ft)", 500, 10000, 1500)
bedrooms = st.number_input("Bedrooms", 1, 10, 3)
bathrooms = st.number_input("Bathrooms", 1, 10, 2)
stories = st.number_input("Stories", 1, 5, 1)
parking = st.number_input("Parking spaces", 0, 5, 1)

mainroad = st.selectbox("Main Road", [0, 1])
guestroom = st.selectbox("Guest Room", [0, 1])
basement = st.selectbox("Basement", [0, 1])
hotwaterheating = st.selectbox("Hot Water Heating", [0, 1])
airconditioning = st.selectbox("Air Conditioning", [0, 1])
prefarea = st.selectbox("Preferred Area", [0, 1])

furnishingstatus = st.selectbox("Furnishing Status", [0, 1, 2])

# predict button
if st.button("Predict Price"):
    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }])

    prediction = model.predict(input_data)
    st.success(f"🏠 Predicted Price: {int(prediction[0])}")