
import pandas as pd

# Load dataset
df = pd.read_csv("data/weather_data.csv")

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nDATASET SIZE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nSTATISTICAL SUMMARY")
print(df.describe())
