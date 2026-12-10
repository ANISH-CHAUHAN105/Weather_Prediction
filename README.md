# Weather Prediction Using Machine Learning

## Project Overview
This project uses Machine Learning to predict the possibility of rainfall based on historical weather observations.

A Random Forest Classification algorithm is used to classify weather conditions into two categories: Rain and No Rain.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- JupyterLab

## Input Features
- Temperature
- Humidity
- Rainfall
- Wind Speed
- Atmospheric Pressure

## Algorithm
Random Forest Classifier

## Dataset
The project uses historical weather observations from January 2021 to December 2025, containing 1,826 records.

The target variable is created using the rainfall value of the next day's observation.

## Model Performance
- Training records: 1,460
- Testing records: 365
- Test accuracy: 87.95%

## How to Run

1. Install the required Python libraries.
2. Open the project folder.
3. Run the Streamlit application:

```bash
streamlit run app.py
```

## Output
The application displays:
- Rain or No Rain prediction
- Estimated rain probability
- Historical rainfall graph

## Limitations
- Uses historical weather data.
- Does not fetch live weather information.
- Predictions depend on the quality and coverage of the dataset.
- Intended for educational purposes, not operational weather forecasting.