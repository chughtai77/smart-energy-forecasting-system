# ============================================================
# MACHINE LEARNING MODEL TRAINING
# AI-Based Household Electricity Consumption Forecasting System
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD TRAINING AND TESTING DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("LOADING MACHINE LEARNING DATA")
    print("=" * 70)

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]

    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

    print("\nDataset loaded successfully!")

    print(f"Training features: {X_train.shape}")

    print(f"Testing features: {X_test.shape}")

    print(f"Training target: {y_train.shape}")

    print(f"Testing target: {y_test.shape}")

    return X_train, X_test, y_train, y_test


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_models():

    print("\n" + "=" * 70)
    print("INITIALIZING MACHINE LEARNING MODELS")
    print("=" * 70)

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )

    }

    for model_name in models:

        print(f"- {model_name}")

    return models


# ============================================================
# TRAIN AND EVALUATE MODELS
# ============================================================

def train_and_evaluate(
    models,
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 70)
    print("TRAINING MACHINE LEARNING MODELS")
    print("=" * 70)

    results = []

    trained_models = {}

    predictions = {}

    for model_name, model in models.items():

        print("\n" + "-" * 70)

        print(f"TRAINING: {model_name}")

        print("-" * 70)

        # Train model
        model.fit(X_train, y_train)

        print("Training completed successfully!")

        # Generate predictions
        y_pred = model.predict(X_test)

        predictions[model_name] = y_pred

        # Calculate evaluation metrics
        mae = mean_absolute_error(
            y_test,
            y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                y_pred
            )
        )

        r2 = r2_score(
            y_test,
            y_pred
        )

        # Store results
        results.append({

            "Model": model_name,

            "MAE": mae,

            "RMSE": rmse,

            "R2_Score": r2

        })

        trained_models[model_name] = model

        print("\nModel Evaluation:")

        print(f"MAE:  {mae:.4f}")

        print(f"RMSE: {rmse:.4f}")

        print(f"R2 Score: {r2:.4f}")

    results_df = pd.DataFrame(results)

    return results_df, trained_models, predictions


# ============================================================
# MODEL COMPARISON
# ============================================================

def compare_models(results_df):

    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 70)

    # Sort by lowest MAE
    results_df = results_df.sort_values(
        by="MAE",
        ascending=True
    ).reset_index(drop=True)

    print("\n")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Best model
    best_model_name = results_df.iloc[0]["Model"]

    print("\n" + "=" * 70)

    print(f"BEST MODEL BASED ON MAE: {best_model_name}")

    print("=" * 70)

    return results_df, best_model_name


# ============================================================
# SAVE TRAINED MODELS
# ============================================================

def save_models(trained_models):

    print("\n" + "=" * 70)
    print("SAVING TRAINED MODELS")
    print("=" * 70)

    for model_name, model in trained_models.items():

        # Create filename
        filename = (
            model_name.lower()
            .replace(" ", "_")
            + ".joblib"
        )

        model_path = MODEL_DIR / filename

        # Save model
        joblib.dump(
            model,
            model_path
        )

        print(f"Saved: {model_path}")


# ============================================================
# SAVE MODEL PERFORMANCE
# ============================================================

def save_results(results_df):

    print("\n" + "=" * 70)
    print("SAVING MODEL PERFORMANCE")
    print("=" * 70)

    output_path = DATA_DIR / "model_results.csv"

    results_df.to_csv(
        output_path,
        index=False
    )

    print(f"Results saved to: {output_path}")


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    y_test,
    predictions,
    test_timestamps
):

    print("\n" + "=" * 70)
    print("SAVING MODEL PREDICTIONS")
    print("=" * 70)

    prediction_df = pd.DataFrame()

    prediction_df["datetime"] = test_timestamps

    prediction_df["Actual_Energy_kWh"] = y_test.values

    for model_name, y_pred in predictions.items():

        column_name = (
            model_name
            .replace(" ", "_")
            + "_Prediction"
        )

        prediction_df[column_name] = y_pred

    output_path = DATA_DIR / "model_predictions.csv"

    prediction_df.to_csv(
        output_path,
        index=False
    )

    print(f"Predictions saved to: {output_path}")


# ============================================================
# SAVE BEST MODEL
# ============================================================

def save_best_model(
    trained_models,
    best_model_name
):

    print("\n" + "=" * 70)
    print("SAVING BEST MODEL")
    print("=" * 70)

    best_model = trained_models[best_model_name]

    output_path = MODEL_DIR / "best_model.joblib"

    joblib.dump(
        best_model,
        output_path
    )

    print(f"Best model: {best_model_name}")

    print(f"Saved to: {output_path}")


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    trained_models,
    X_train
):

    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70)

    for model_name, model in trained_models.items():

        if hasattr(model, "feature_importances_"):

            importance_df = pd.DataFrame({

                "Feature": X_train.columns,

                "Importance": model.feature_importances_

            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False
            )

            print(f"\n{model_name} - Top 10 Features:")

            print(
                importance_df.head(10).to_string(
                    index=False
                )
            )

            output_path = (
                DATA_DIR
                / f"{model_name.lower().replace(' ', '_')}_feature_importance.csv"
            )

            importance_df.to_csv(
                output_path,
                index=False
            )

            print(
                f"Feature importance saved: {output_path}"
            )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n")

    print("=" * 70)

    print("MACHINE LEARNING TRAINING STARTED")

    print("=" * 70)

    # Load datasets
    X_train, X_test, y_train, y_test = load_data()

    # Initialize models
    models = create_models()

    # Train and evaluate
    (
        results_df,
        trained_models,
        predictions
    ) = train_and_evaluate(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Compare models
    results_df, best_model_name = compare_models(
        results_df
    )

    # Save models
    save_models(
        trained_models
    )

    # Save performance results
    save_results(
        results_df
    )

    # Load test timestamps
    test_timestamps = pd.read_csv(
        DATA_DIR / "test_timestamps.csv"
    ).iloc[:, 0]

    # Save predictions
    save_predictions(
        y_test,
        predictions,
        test_timestamps
    )

    # Save best model
    save_best_model(
        trained_models,
        best_model_name
    )

    # Feature importance
    save_feature_importance(
        trained_models,
        X_train
    )

    print("\n")

    print("=" * 70)

    print("MACHINE LEARNING TRAINING COMPLETED SUCCESSFULLY")

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()