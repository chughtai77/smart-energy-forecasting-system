import sqlite3
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "energy_data.db"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "eda_plots"
)


# ============================================================
# LOAD DATA FROM SQLITE
# ============================================================

def load_data():

    print("\nConnecting to SQLite database...")

    if not DATABASE_FILE.exists():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_FILE}"
        )

    connection = sqlite3.connect(DATABASE_FILE)

    try:

        df = pd.read_sql_query(
            "SELECT * FROM hourly_consumption",
            connection
        )

    finally:

        connection.close()

    print(f"Loaded {len(df):,} records successfully.")

    return df


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(df):

    print("\nPreparing dataset...")

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    df = df.dropna(subset=["datetime"])

    df = df.sort_values("datetime")

    df["Hour"] = df["datetime"].dt.hour
    df["Day"] = df["datetime"].dt.day
    df["Month"] = df["datetime"].dt.month
    df["Year"] = df["datetime"].dt.year
    df["DayOfWeek"] = df["datetime"].dt.dayofweek
    df["DayName"] = df["datetime"].dt.day_name()

    return df


# ============================================================
# DATASET OVERVIEW
# ============================================================

def dataset_overview(df):

    print("\n" + "=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)

    print(f"\nNumber of records: {len(df):,}")
    print(f"Number of columns: {len(df.columns)}")

    print(f"\nStart Date: {df['datetime'].min()}")
    print(f"End Date:   {df['datetime'].max()}")

    print("\nDATA TYPES")
    print("-" * 50)

    print(df.dtypes)

    print("\nMISSING VALUES")
    print("-" * 50)

    print(df.isnull().sum())

    print("\nDUPLICATE RECORDS")
    print("-" * 50)

    print(df.duplicated().sum())

    print("\nDESCRIPTIVE STATISTICS")
    print("-" * 50)

    print(df.describe())


# ============================================================
# ENERGY CONSUMPTION STATISTICS
# ============================================================

def consumption_statistics(df):

    column = "Hourly_Energy_kWh"

    print("\n" + "=" * 70)
    print("ENERGY CONSUMPTION STATISTICS")
    print("=" * 70)

    statistics = df[column].describe()

    print(f"\nMean:       {df[column].mean():.4f} kWh")
    print(f"Median:     {df[column].median():.4f} kWh")
    print(f"Minimum:    {df[column].min():.4f} kWh")
    print(f"Maximum:    {df[column].max():.4f} kWh")
    print(f"Std Dev:    {df[column].std():.4f} kWh")
    print(f"25th Pct:   {df[column].quantile(0.25):.4f} kWh")
    print(f"50th Pct:   {df[column].quantile(0.50):.4f} kWh")
    print(f"75th Pct:   {df[column].quantile(0.75):.4f} kWh")


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

def create_output_directory():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# PLOT 1: CONSUMPTION OVER TIME
# ============================================================

def plot_consumption_over_time(df):

    plt.figure(figsize=(16, 6))

    plt.plot(
        df["datetime"],
        df["Hourly_Energy_kWh"],
        linewidth=0.5,
        alpha=0.7
    )

    plt.title(
        "Hourly Electricity Consumption Over Time",
        fontsize=16
    )

    plt.xlabel("Date")
    plt.ylabel("Energy Consumption (kWh)")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "consumption_over_time.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PLOT 2: AVERAGE CONSUMPTION BY HOUR
# ============================================================

def plot_hourly_consumption(df):

    hourly_average = df.groupby("Hour")[
        "Hourly_Energy_kWh"
    ].mean()

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=hourly_average.index,
        y=hourly_average.values
    )

    plt.title(
        "Average Electricity Consumption by Hour",
        fontsize=16
    )

    plt.xlabel("Hour of Day")
    plt.ylabel("Average Consumption (kWh)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "hourly_consumption.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PLOT 3: CONSUMPTION BY WEEKDAY
# ============================================================

def plot_weekday_consumption(df):

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    weekday_average = df.groupby("DayName")[
        "Hourly_Energy_kWh"
    ].mean()

    weekday_average = weekday_average.reindex(
        weekday_order
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=weekday_average.index,
        y=weekday_average.values
    )

    plt.title(
        "Average Electricity Consumption by Weekday",
        fontsize=16
    )

    plt.xlabel("Day of Week")
    plt.ylabel("Average Consumption (kWh)")

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weekday_consumption.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PLOT 4: CONSUMPTION BY MONTH
# ============================================================

def plot_monthly_consumption(df):

    monthly_average = df.groupby("Month")[
        "Hourly_Energy_kWh"
    ].mean()

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=monthly_average.index,
        y=monthly_average.values
    )

    plt.title(
        "Average Electricity Consumption by Month",
        fontsize=16
    )

    plt.xlabel("Month")
    plt.ylabel("Average Consumption (kWh)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "monthly_consumption.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PLOT 5: CONSUMPTION DISTRIBUTION
# ============================================================

def plot_consumption_distribution(df):

    plt.figure(figsize=(12, 6))

    sns.histplot(
        df["Hourly_Energy_kWh"],
        bins=50,
        kde=True
    )

    plt.title(
        "Distribution of Hourly Electricity Consumption",
        fontsize=16
    )

    plt.xlabel("Energy Consumption (kWh)")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "consumption_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PLOT 6: CONSUMPTION BOXPLOT
# ============================================================

def plot_consumption_boxplot(df):

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        x=df["Hourly_Energy_kWh"]
    )

    plt.title(
        "Hourly Electricity Consumption Boxplot",
        fontsize=16
    )

    plt.xlabel("Energy Consumption (kWh)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "consumption_boxplot.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PLOT 7: CORRELATION HEATMAP
# ============================================================

def plot_correlation_heatmap(df):

    numerical_columns = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
        "Hourly_Energy_kWh"
    ]

    correlation_matrix = df[
        numerical_columns
    ].corr()

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True
    )

    plt.title(
        "Correlation Heatmap of Electricity Variables",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    return correlation_matrix


# ============================================================
# PLOT 8: DAILY CONSUMPTION TREND
# ============================================================

def plot_daily_consumption(df):

    daily_consumption = df.groupby(
        df["datetime"].dt.date
    )["Hourly_Energy_kWh"].sum()

    plt.figure(figsize=(16, 6))

    plt.plot(
        daily_consumption.index,
        daily_consumption.values,
        linewidth=1
    )

    plt.title(
        "Daily Electricity Consumption Trend",
        fontsize=16
    )

    plt.xlabel("Date")
    plt.ylabel("Daily Energy Consumption (kWh)")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "daily_consumption_trend.png",
        dpi=300
    )

    plt.close()


# ============================================================
# PATTERN IDENTIFICATION
# ============================================================

def identify_patterns(df):

    print("\n" + "=" * 70)
    print("ELECTRICITY CONSUMPTION PATTERN ANALYSIS")
    print("=" * 70)

    hourly_average = df.groupby("Hour")[
        "Hourly_Energy_kWh"
    ].mean()

    weekday_average = df.groupby("DayName")[
        "Hourly_Energy_kWh"
    ].mean()

    monthly_average = df.groupby("Month")[
        "Hourly_Energy_kWh"
    ].mean()

    print("\nHOURLY PATTERNS")

    print(
        f"Highest Consumption Hour: "
        f"{hourly_average.idxmax():02d}:00"
    )

    print(
        f"Lowest Consumption Hour: "
        f"{hourly_average.idxmin():02d}:00"
    )

    print("\nWEEKDAY PATTERNS")

    print(
        f"Highest Consumption Day: "
        f"{weekday_average.idxmax()}"
    )

    print(
        f"Lowest Consumption Day: "
        f"{weekday_average.idxmin()}"
    )

    print("\nMONTHLY PATTERNS")

    print(
        f"Highest Consumption Month: "
        f"{monthly_average.idxmax()}"
    )

    print(
        f"Lowest Consumption Month: "
        f"{monthly_average.idxmin()}"
    )

    print("\nOVERALL STATISTICS")

    print(
        f"Average Consumption: "
        f"{df['Hourly_Energy_kWh'].mean():.4f} kWh"
    )

    print(
        f"Standard Deviation: "
        f"{df['Hourly_Energy_kWh'].std():.4f} kWh"
    )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("HOUSEHOLD ELECTRICITY CONSUMPTION")
    print("=" * 70)

    try:

        # Load data

        df = load_data()

        # Prepare data

        df = prepare_data(df)

        # Dataset overview

        dataset_overview(df)

        # Consumption statistics

        consumption_statistics(df)

        # Create output directory

        create_output_directory()

        # Generate plots

        print("\nGenerating visualizations...")

        plot_consumption_over_time(df)

        plot_hourly_consumption(df)

        plot_weekday_consumption(df)

        plot_monthly_consumption(df)

        plot_consumption_distribution(df)

        plot_consumption_boxplot(df)

        correlation_matrix = plot_correlation_heatmap(df)

        plot_daily_consumption(df)

        # Identify patterns

        identify_patterns(df)

        # Correlation analysis

        print("\n" + "=" * 70)
        print("CORRELATION ANALYSIS")
        print("=" * 70)

        print(correlation_matrix)

        # Final report

        print("\n" + "=" * 70)
        print("EDA COMPLETED SUCCESSFULLY")
        print("=" * 70)

        print(f"\nCharts saved to:")
        print(OUTPUT_DIR)

    except Exception as error:

        print("\nERROR DURING EDA:")
        print(error)


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    main()