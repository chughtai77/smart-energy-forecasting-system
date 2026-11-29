# ============================================================
# NEXT-HOUR ELECTRICITY CONSUMPTION PREDICTION
# AI-Based Household Electricity Consumption Forecasting System
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np

import joblib


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hourly_consumption.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_model.joblib"
)


# ============================================================
# LOAD HISTORICAL DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("LOADING HISTORICAL ELECTRICITY DATA")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)

    df["datetime"] = pd.to_datetime(df["datetime"])

    df = df.sort_values("datetime").reset_index(drop=True)

    print(f"Records loaded: {len(df):,}")

    print(f"Latest timestamp: {df['datetime'].max()}")

    return df


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    print("\n" + "=" * 70)
    print("LOADING TRAINED MODEL")
    print("=" * 70)

    model = joblib.load(MODEL_PATH)

    print("Best model loaded successfully!")

    return model


# ============================================================
# PREPARE FEATURES FOR NEXT-HOUR PREDICTION
# ============================================================

def prepare_features(df):

    print("\n" + "=" * 70)
    print("PREPARING FEATURES FOR PREDICTION")
    print("=" * 70)

    consumption = df["Hourly_Energy_kWh"]

    latest_datetime = df["datetime"].iloc[-1]

    next_datetime = latest_datetime + pd.Timedelta(hours=1)

    # --------------------------------------------------------
    # TIME FEATURES
    # --------------------------------------------------------

    hour = next_datetime.hour

    day = next_datetime.day

    day_of_week = next_datetime.dayofweek

    month = next_datetime.month

    year = next_datetime.year

    is_weekend = int(day_of_week in [5, 6])

    # --------------------------------------------------------
    # LAG FEATURES
    # --------------------------------------------------------

    lag_1 = consumption.iloc[-1]

    lag_2 = consumption.iloc[-2]

    lag_3 = consumption.iloc[-3]

    lag_24 = consumption.iloc[-24]

    lag_48 = consumption.iloc[-48]

    lag_168 = consumption.iloc[-168]

    # --------------------------------------------------------
    # ROLLING FEATURES
    # --------------------------------------------------------

    rolling_mean_3 = consumption.iloc[-3:].mean()

    rolling_mean_24 = consumption.iloc[-24:].mean()

    rolling_mean_168 = consumption.iloc[-168:].mean()

    rolling_std_24 = consumption.iloc[-24:].std()

    # --------------------------------------------------------
    # CREATE FEATURE DATAFRAME
    # --------------------------------------------------------

    features = pd.DataFrame({

        "Hour": [hour],

        "Day": [day],

        "DayOfWeek": [day_of_week],

        "Month": [month],

        "Year": [year],

        "IsWeekend": [is_weekend],

        "Lag_1": [lag_1],

        "Lag_2": [lag_2],

        "Lag_3": [lag_3],

        "Lag_24": [lag_24],

        "Lag_48": [lag_48],

        "Lag_168": [lag_168],

        "Rolling_Mean_3": [rolling_mean_3],

        "Rolling_Mean_24": [rolling_mean_24],

        "Rolling_Mean_168": [rolling_mean_168],

        "Rolling_Std_24": [rolling_std_24]

    })

    print("\nPrediction timestamp:")

    print(next_datetime)

    print("\nFeatures prepared successfully!")

    print(features.to_string(index=False))

    return features, next_datetime


# ============================================================
# GENERATE PREDICTION
# ============================================================

def predict_consumption(model, features):

    print("\n" + "=" * 70)

    print("GENERATING ELECTRICITY CONSUMPTION PREDICTION")

    print("=" * 70)

    prediction = model.predict(features)

    predicted_consumption = float(prediction[0])

    # Electricity consumption cannot be negative
    predicted_consumption = max(
        0,
        predicted_consumption
    )

    return predicted_consumption


# ============================================================
# DISPLAY PREDICTION
# ============================================================

def display_prediction(
    predicted_consumption,
    next_datetime,
    df
):

    print("\n")

    print("=" * 70)

    print("NEXT-HOUR ELECTRICITY CONSUMPTION FORECAST")

    print("=" * 70)

    print(f"\nForecast Date and Time: {next_datetime}")

    print(
        f"\nPredicted Electricity Consumption: "
        f"{predicted_consumption:.4f} kWh"
    )

    # Calculate historical average
    historical_average = df["Hourly_Energy_kWh"].mean()

    print(
        f"\nHistorical Average Consumption: "
        f"{historical_average:.4f} kWh"
    )

    difference = (
        predicted_consumption
        - historical_average
    )

    print(
        f"Difference from Historical Average: "
        f"{difference:.4f} kWh"
    )

    if predicted_consumption > historical_average:

        print("\nConsumption is predicted to be ABOVE historical average.")

    elif predicted_consumption < historical_average:

        print("\nConsumption is predicted to be BELOW historical average.")

    else:

        print("\nConsumption is predicted to be equal to historical average.")

    print("\n")

    print("=" * 70)

    print("PREDICTION COMPLETED SUCCESSFULLY")

    print("=" * 70)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n")

    print("=" * 70)

    print("ELECTRICITY CONSUMPTION PREDICTION SYSTEM")

    print("=" * 70)

    # Load historical data
    df = load_data()

    # Load trained model
    model = load_model()

    # Prepare prediction features
    features, next_datetime = prepare_features(df)

    # Generate prediction
    predicted_consumption = predict_consumption(
        model,
        features
    )

    # Display prediction
    display_prediction(
        predicted_consumption,
        next_datetime,
        df
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()