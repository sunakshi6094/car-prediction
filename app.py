
import streamlit as st
import pandas as pd
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# Load Compressed Trained Model
@st.cache_resource
def load_model():
    return joblib.load("car_price_model_compressed.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}

h1, h2, h3 {
    color: #42e8e0 !important;
}

div.stButton > button {
    background-color: #42e8e0;
    color: #101827;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
    width: 100%;
    border: none;
}

div.stButton > button:hover {
    background-color: #20c5bd;
}

.result-card {
    background-color: #1c2a3d;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #42e8e0;
}
</style>
""", unsafe_allow_html=True)


# Header
st.title("🚗 Car Price Prediction")

st.write(
    "An intelligent Machine Learning application "
    "to estimate used car selling prices."
)

st.divider()


# Introduction
st.subheader("Enter Your Car Details")

st.write(
    "Fill in the information below to estimate your car price."
)


# Input Fields
col1, col2 = st.columns(2)

with col1:

    brand = st.selectbox(
        "Car Brand",
        [
            "Maruti", "Hyundai", "Honda", "Toyota",
            "Ford", "Mahindra", "Tata", "Volkswagen",
            "Renault", "BMW", "Audi", "Mercedes-Benz",
            "Kia", "Skoda", "Nissan", "Datsun",
            "Chevrolet", "Fiat", "Jeep", "Volvo",
            "Jaguar", "Land Rover", "MG", "Lexus",
            "Isuzu", "Ambassador", "Ashok", "Opel"
        ]
    )

    fuel = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
    )

    seller_type = st.selectbox(
        "Seller Type",
        ["Individual", "Dealer", "Trustmark Dealer"]
    )

    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic"]
    )

    owner = st.selectbox(
        "Owner",
        [
            "First Owner",
            "Second Owner",
            "Third Owner",
            "Fourth & Above Owner",
            "Test Drive Car"
        ]
    )


with col2:

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=2026,
        value=2020
    )

    km_driven = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=1000000,
        value=30000
    )

    mileage = st.number_input(
        "Mileage (km/l or km/kg)",
        min_value=0.0,
        max_value=100.0,
        value=20.0
    )

    engine = st.number_input(
        "Engine Capacity (CC)",
        min_value=0.0,
        max_value=10000.0,
        value=1200.0
    )

    max_power = st.number_input(
        "Maximum Power (bhp)",
        min_value=0.0,
        max_value=2000.0,
        value=80.0
    )

    seats = st.selectbox(
        "Number of Seats",
        [2, 4, 5, 6, 7, 8, 9, 10, 14],
        index=2
    )


st.divider()


# Prediction
if st.button("🚀 Predict Car Price"):

    car_age = 2026 - year

    input_data = pd.DataFrame([{
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
        "brand": brand,
        "car_age": car_age
    }])

    try:

        # Match model training columns
        input_data = input_data[model.feature_names_in_]

        # Predict price
        prediction = model.predict(input_data)[0]

        st.success("Car Price Predicted Successfully!")

        st.markdown(
            f"""
            <div class="result-card">
                <h3>Estimated Car Price</h3>
                <h1>₹ {prediction:,.0f}</h1>
                <p>Predicted using Random Forest Regression</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info(
            "Note: This is an estimated price. "
            "Actual market prices may vary."
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")


# About Project
st.divider()

st.subheader("About This Project")

st.write("""
This project uses a Random Forest Regression model
to predict used car selling prices.

**Technologies Used:**
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Streamlit

**Model:** Random Forest Regressor
""")

st.caption("Car Price Prediction | Machine Learning Project")
