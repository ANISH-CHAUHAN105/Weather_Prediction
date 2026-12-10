import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("models/weather_model.pkl")

# Load historical data
df = pd.read_csv("data/weather_data.csv")

# Page configuration
st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌦️",
    layout="wide"
)

# Main heading
col1, col2, col3 = st.columns(3)

col1.metric("Model Accuracy", "87.95%")
col2.metric("Training Records", "1,460")
col3.metric("Testing Records", "365")
st.title("🌦️ Weather Prediction Using Machine Learning")
st.write(
    "A Random Forest-based system for predicting "
    "the possibility of rainfall."
)

st.divider()

# Input section
st.header("Enter Weather Conditions")

col1, col2 = st.columns(2)

with col1:
    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=60.0,
        value=25.8
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0,
        max_value=100,
        value=63
    )

    rainfall = st.number_input(
        "Current Rainfall (mm)",
        min_value=0.0,
        max_value=500.0,
        value=0.0
    )

with col2:
    wind_speed = st.number_input(
        "Wind Speed",
        min_value=0.0,
        max_value=200.0,
        value=15.0
    )

    pressure = st.number_input(
        "Atmospheric Pressure (hPa)",
        min_value=800.0,
        max_value=1100.0,
        value=952.2
    )

# Prediction button
if st.button("Predict Rainfall", type="primary"):

    # Prepare input in the same feature order used during training
    input_data = pd.DataFrame([{
        "temperature": temperature,
        "humidity": humidity,
        "rainfall": rainfall,
        "wind_speed": wind_speed,
        "pressure": pressure
    }])

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Get probability for Rain class
    rain_class_index = list(model.classes_).index(1)
    rain_probability = model.predict_proba(
        input_data
    )[0][rain_class_index]

    st.divider()
    st.header("Prediction Result")

    if prediction == 1:
        st.success("🌧️ Rain is likely in the next day.")
    else:
        st.info("☀️ Rain is less likely in the next day.")

    st.metric(
        "Estimated Rain Probability",
        f"{rain_probability * 100:.2f}%"
    )

    st.caption(
        "Probability is estimated by the trained model "
        "and is not a guarantee of actual rainfall."
    )

st.divider()

# Historical rainfall visualization
st.header("Historical Rainfall Analysis")

df["date"] = pd.to_datetime(df["date"])

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    df["date"],
    df["rainfall"],
    linewidth=0.8
)

ax.set_xlabel("Date")
ax.set_ylabel("Rainfall (mm)")
ax.set_title("Historical Rainfall Trend")
ax.grid(True, alpha=0.3)

st.pyplot(fig)
plt.close(fig)

st.divider()

st.caption(
    "Developed as an educational Machine Learning project "
    "using Python, Random Forest and Streamlit."
)
