# ============================================================
# MODEL EVALUATION AND VISUALIZATION
# AI-Based Household Electricity Consumption Forecasting System
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"

PLOT_DIR = DATA_DIR / "model_evaluation_plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD RESULTS
# ============================================================

def load_results():

    print("=" * 70)
    print("LOADING MODEL EVALUATION DATA")
    print("=" * 70)

    predictions = pd.read_csv(
        DATA_DIR / "model_predictions.csv"
    )

    results = pd.read_csv(
        DATA_DIR / "model_results.csv"
    )

    predictions["datetime"] = pd.to_datetime(
        predictions["datetime"]
    )

    print("Predictions loaded successfully!")

    print(f"Prediction records: {len(predictions):,}")

    print("\nModel results:")

    print(results.to_string(index=False))

    return predictions, results


# ============================================================
# ACTUAL VS PREDICTED CONSUMPTION
# ============================================================

def plot_actual_vs_predicted(predictions):

    print("\nGenerating actual vs predicted plot...")

    # Use the best model
    prediction_column = "Gradient_Boosting_Prediction"

    # Use a subset for readability
    sample_size = min(500, len(predictions))

    plot_data = predictions.iloc[:sample_size]

    plt.figure(figsize=(15, 7))

    plt.plot(
        plot_data["datetime"],
        plot_data["Actual_Energy_kWh"],
        label="Actual Consumption",
        linewidth=2
    )

    plt.plot(
        plot_data["datetime"],
        plot_data[prediction_column],
        label="Predicted Consumption",
        linewidth=2
    )

    plt.title(
        "Actual vs Predicted Electricity Consumption",
        fontsize=16
    )

    plt.xlabel("Date and Time")

    plt.ylabel("Electricity Consumption (kWh)")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.xticks(rotation=45)

    plt.tight_layout()

    output_path = PLOT_DIR / "actual_vs_predicted.png"

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print(f"Saved: {output_path}")


# ============================================================
# PREDICTION SCATTER PLOT
# ============================================================

def plot_prediction_scatter(predictions):

    print("\nGenerating prediction scatter plot...")

    prediction_column = "Gradient_Boosting_Prediction"

    actual = predictions["Actual_Energy_kWh"]

    predicted = predictions[prediction_column]

    plt.figure(figsize=(8, 8))

    plt.scatter(
        actual,
        predicted,
        alpha=0.4
    )

    # Perfect prediction reference line
    minimum = min(
        actual.min(),
        predicted.min()
    )

    maximum = max(
        actual.max(),
        predicted.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        linewidth=2,
        label="Perfect Prediction"
    )

    plt.title(
        "Actual vs Predicted Consumption",
        fontsize=16
    )

    plt.xlabel("Actual Consumption (kWh)")

    plt.ylabel("Predicted Consumption (kWh)")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = PLOT_DIR / "prediction_scatter.png"

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print(f"Saved: {output_path}")


# ============================================================
# RESIDUAL ANALYSIS
# ============================================================

def plot_residuals(predictions):

    print("\nGenerating residual analysis...")

    prediction_column = "Gradient_Boosting_Prediction"

    residuals = (
        predictions["Actual_Energy_kWh"]
        - predictions[prediction_column]
    )

    plt.figure(figsize=(10, 7))

    plt.hist(
        residuals,
        bins=50,
        edgecolor="black",
        alpha=0.7
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=2,
        label="Zero Error"
    )

    plt.title(
        "Prediction Error Distribution",
        fontsize=16
    )

    plt.xlabel("Prediction Error (kWh)")

    plt.ylabel("Frequency")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = PLOT_DIR / "residual_distribution.png"

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print(f"Saved: {output_path}")


# ============================================================
# MODEL PERFORMANCE COMPARISON
# ============================================================

def plot_model_comparison(results):

    print("\nGenerating model comparison charts...")

    metrics = [
        "MAE",
        "RMSE",
        "R2_Score"
    ]

    for metric in metrics:

        plt.figure(figsize=(10, 6))

        plt.bar(
            results["Model"],
            results[metric]
        )

        plt.title(
            f"Model Comparison - {metric}",
            fontsize=16
        )

        plt.xlabel("Machine Learning Model")

        plt.ylabel(metric)

        plt.xticks(rotation=20)

        plt.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        output_path = (
            PLOT_DIR
            / f"model_comparison_{metric.lower()}.png"
        )

        plt.savefig(
            output_path,
            dpi=300
        )

        plt.close()

        print(f"Saved: {output_path}")


# ============================================================
# ERROR ANALYSIS
# ============================================================

def display_error_analysis(predictions):

    print("\n" + "=" * 70)

    print("ERROR ANALYSIS")

    print("=" * 70)

    prediction_column = "Gradient_Boosting_Prediction"

    actual = predictions["Actual_Energy_kWh"]

    predicted = predictions[prediction_column]

    errors = actual - predicted

    absolute_errors = np.abs(errors)

    print("\nBest Model: Gradient Boosting")

    print(f"Mean Error: {errors.mean():.4f} kWh")

    print(f"Mean Absolute Error: {absolute_errors.mean():.4f} kWh")

    print(f"Maximum Absolute Error: {absolute_errors.max():.4f} kWh")

    print(f"Minimum Absolute Error: {absolute_errors.min():.4f} kWh")

    print(f"Error Standard Deviation: {errors.std():.4f} kWh")

    print("\nError Statistics:")

    print(errors.describe())


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n")

    print("=" * 70)

    print("MODEL EVALUATION STARTED")

    print("=" * 70)

    # Load results
    predictions, results = load_results()

    # Generate visualizations
    plot_actual_vs_predicted(predictions)

    plot_prediction_scatter(predictions)

    plot_residuals(predictions)

    plot_model_comparison(results)

    # Error analysis
    display_error_analysis(predictions)

    print("\n")

    print("=" * 70)

    print("MODEL EVALUATION COMPLETED SUCCESSFULLY")

    print("=" * 70)

    print("\nCharts saved to:")

    print(PLOT_DIR)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()