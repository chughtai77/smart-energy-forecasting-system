# ============================================================
# FEATURE ENGINEERING
# AI-Based Household Electricity Consumption Forecasting System
# ============================================================

import sqlite3
from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = PROJECT_ROOT / "data" / "processed" / "energy_data.db"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "engineered_dataset.csv"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("LOADING DATA FROM SQLITE DATABASE")
    print("=" * 70)

    connection = sqlite3.connect(DATABASE_PATH)

    query = """
        SELECT *
        FROM hourly_consumption
        ORDER BY datetime
    """

    df = pd.read_sql_query(query, connection)

    connection.close()

    df["datetime"] = pd.to_datetime(df["datetime"])

    print(f"Dataset loaded successfully")
    print(f"Total records: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_time_features(df):

    print("\n" + "=" * 70)
    print("CREATING TIME FEATURES")
    print("=" * 70)

    df["Hour"] = df["datetime"].dt.hour

    df["Day"] = df["datetime"].dt.day

    df["DayOfWeek"] = df["datetime"].dt.dayofweek

    df["Month"] = df["datetime"].dt.month

    df["Year"] = df["datetime"].dt.year

    df["IsWeekend"] = (
        df["DayOfWeek"].isin([5, 6]).astype(int)
    )

    print("Time features created:")
    print("- Hour")
    print("- Day")
    print("- DayOfWeek")
    print("- Month")
    print("- Year")
    print("- IsWeekend")

    return df


# ============================================================
# LAG FEATURES
# ============================================================

def create_lag_features(df):

    print("\n" + "=" * 70)
    print("CREATING LAG FEATURES")
    print("=" * 70)

    target_column = "Hourly_Energy_kWh"

    # Previous hour consumption
    df["Lag_1"] = df[target_column].shift(1)

    # Previous 2 hours
    df["Lag_2"] = df[target_column].shift(2)

    # Previous 3 hours
    df["Lag_3"] = df[target_column].shift(3)

    # Previous 24 hours
    df["Lag_24"] = df[target_column].shift(24)

    # Previous 48 hours
    df["Lag_48"] = df[target_column].shift(48)

    # Previous 7 days (168 hours)
    df["Lag_168"] = df[target_column].shift(168)

    print("Lag features created:")
    print("- Lag_1")
    print("- Lag_2")
    print("- Lag_3")
    print("- Lag_24")
    print("- Lag_48")
    print("- Lag_168")

    return df


# ============================================================
# ROLLING STATISTICS
# ============================================================

def create_rolling_features(df):

    print("\n" + "=" * 70)
    print("CREATING ROLLING FEATURES")
    print("=" * 70)

    target_column = "Hourly_Energy_kWh"

    # Shift by 1 hour to prevent data leakage
    previous_consumption = df[target_column].shift(1)

    # Rolling mean of previous 3 hours
    df["Rolling_Mean_3"] = (
        previous_consumption
        .rolling(window=3)
        .mean()
    )

    # Rolling mean of previous 24 hours
    df["Rolling_Mean_24"] = (
        previous_consumption
        .rolling(window=24)
        .mean()
    )

    # Rolling mean of previous 7 days
    df["Rolling_Mean_168"] = (
        previous_consumption
        .rolling(window=168)
        .mean()
    )

    # Rolling standard deviation of previous 24 hours
    df["Rolling_Std_24"] = (
        previous_consumption
        .rolling(window=24)
        .std()
    )

    print("Rolling features created:")
    print("- Rolling_Mean_3")
    print("- Rolling_Mean_24")
    print("- Rolling_Mean_168")
    print("- Rolling_Std_24")

    return df


# ============================================================
# REMOVE INVALID RECORDS
# ============================================================

def remove_missing_features(df):

    print("\n" + "=" * 70)
    print("REMOVING RECORDS WITH MISSING FEATURES")
    print("=" * 70)

    initial_records = len(df)

    df = df.dropna()

    removed_records = initial_records - len(df)

    print(f"Initial records: {initial_records:,}")
    print(f"Removed records: {removed_records:,}")
    print(f"Remaining records: {len(df):,}")

    return df


# ============================================================
# FEATURE SUMMARY
# ============================================================

def display_feature_summary(df):

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 70)

    print(f"Total records: {len(df):,}")

    print(f"Total features: {len(df.columns)}")

    print("\nDataset columns:")

    for column in df.columns:

        print(f"- {column}")

    print("\nMissing values:")

    print(df.isnull().sum())

    print("\nSample engineered data:")

    print(df.head(5).to_string())


# ============================================================
# SAVE ENGINEERED DATASET
# ============================================================

def save_dataset(df):

    print("\n" + "=" * 70)
    print("SAVING ENGINEERED DATASET")
    print("=" * 70)

    df.to_csv(OUTPUT_PATH, index=False)

    print("Dataset saved successfully!")

    print(f"Location: {OUTPUT_PATH}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("FEATURE ENGINEERING STARTED")
    print("=" * 70)

    # Load dataset
    df = load_data()

    # Create time features
    df = create_time_features(df)

    # Create lag features
    df = create_lag_features(df)

    # Create rolling features
    df = create_rolling_features(df)

    # Remove missing values generated by lag/rolling features
    df = remove_missing_features(df)

    # Display summary
    display_feature_summary(df)

    # Save dataset
    save_dataset(df)

    print("\n")
    print("=" * 70)
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()