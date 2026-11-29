# ============================================================
# MACHINE LEARNING DATA PREPARATION
# AI-Based Household Electricity Consumption Forecasting System
# ============================================================

from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "engineered_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


# ============================================================
# LOAD ENGINEERED DATASET
# ============================================================

def load_data():

    print("=" * 70)
    print("LOADING ENGINEERED DATASET")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)

    df["datetime"] = pd.to_datetime(df["datetime"])

    df = df.sort_values("datetime").reset_index(drop=True)

    print(f"Dataset loaded successfully")
    print(f"Total records: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")

    return df


# ============================================================
# SELECT FEATURES AND TARGET
# ============================================================

def select_features(df):

    print("\n" + "=" * 70)
    print("SELECTING FEATURES AND TARGET")
    print("=" * 70)

    # Features that will be used by the ML models
    feature_columns = [

        # Time features
        "Hour",
        "Day",
        "DayOfWeek",
        "Month",
        "Year",
        "IsWeekend",

        # Lag features
        "Lag_1",
        "Lag_2",
        "Lag_3",
        "Lag_24",
        "Lag_48",
        "Lag_168",

        # Rolling features
        "Rolling_Mean_3",
        "Rolling_Mean_24",
        "Rolling_Mean_168",
        "Rolling_Std_24"
    ]

    # Target variable
    target_column = "Hourly_Energy_kWh"

    X = df[feature_columns]

    y = df[target_column]

    timestamps = df["datetime"]

    print(f"Number of features: {len(feature_columns)}")

    print("\nSelected features:")

    for feature in feature_columns:

        print(f"- {feature}")

    print(f"\nTarget variable: {target_column}")

    return X, y, timestamps


# ============================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

def split_data(X, y, timestamps):

    print("\n" + "=" * 70)
    print("SPLITTING DATASET")
    print("=" * 70)

    # 80% training data
    # 20% testing data

    split_index = int(len(X) * 0.80)

    X_train = X.iloc[:split_index]

    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]

    y_test = y.iloc[split_index:]

    train_timestamps = timestamps.iloc[:split_index]

    test_timestamps = timestamps.iloc[split_index:]

    print("\nTraining Dataset:")
    print(f"Records: {len(X_train):,}")
    print(
        f"Start Date: {train_timestamps.min()}"
    )
    print(
        f"End Date: {train_timestamps.max()}"
    )

    print("\nTesting Dataset:")
    print(f"Records: {len(X_test):,}")
    print(
        f"Start Date: {test_timestamps.min()}"
    )
    print(
        f"End Date: {test_timestamps.max()}"
    )

    print("\nSplit Ratio:")
    print(f"Training: {len(X_train) / len(X) * 100:.2f}%")
    print(f"Testing: {len(X_test) / len(X) * 100:.2f}%")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        train_timestamps,
        test_timestamps
    )


# ============================================================
# SAVE DATASETS
# ============================================================

def save_datasets(
    X_train,
    X_test,
    y_train,
    y_test,
    train_timestamps,
    test_timestamps
):

    print("\n" + "=" * 70)
    print("SAVING MACHINE LEARNING DATASETS")
    print("=" * 70)

    # Save training features
    X_train.to_csv(
        OUTPUT_DIR / "X_train.csv",
        index=False
    )

    # Save testing features
    X_test.to_csv(
        OUTPUT_DIR / "X_test.csv",
        index=False
    )

    # Save training target
    y_train.to_csv(
        OUTPUT_DIR / "y_train.csv",
        index=False
    )

    # Save testing target
    y_test.to_csv(
        OUTPUT_DIR / "y_test.csv",
        index=False
    )

    # Save timestamps separately
    train_timestamps.to_csv(
        OUTPUT_DIR / "train_timestamps.csv",
        index=False
    )

    test_timestamps.to_csv(
        OUTPUT_DIR / "test_timestamps.csv",
        index=False
    )

    # Save complete training dataset
    train_dataset = X_train.copy()

    train_dataset["Hourly_Energy_kWh"] = y_train.values

    train_dataset["datetime"] = train_timestamps.values

    train_dataset.to_csv(
        OUTPUT_DIR / "train_dataset.csv",
        index=False
    )

    # Save complete testing dataset
    test_dataset = X_test.copy()

    test_dataset["Hourly_Energy_kWh"] = y_test.values

    test_dataset["datetime"] = test_timestamps.values

    test_dataset.to_csv(
        OUTPUT_DIR / "test_dataset.csv",
        index=False
    )

    print("Datasets saved successfully!")

    print("\nGenerated files:")

    print("- X_train.csv")
    print("- X_test.csv")
    print("- y_train.csv")
    print("- y_test.csv")
    print("- train_timestamps.csv")
    print("- test_timestamps.csv")
    print("- train_dataset.csv")
    print("- test_dataset.csv")


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_datasets(X_train, X_test, y_train, y_test):

    print("\n" + "=" * 70)
    print("VALIDATING DATASETS")
    print("=" * 70)

    print("\nTraining Features Shape:")
    print(X_train.shape)

    print("\nTesting Features Shape:")
    print(X_test.shape)

    print("\nTraining Target Shape:")
    print(y_train.shape)

    print("\nTesting Target Shape:")
    print(y_test.shape)

    print("\nMissing Values:")

    print(f"X_train: {X_train.isnull().sum().sum()}")

    print(f"X_test: {X_test.isnull().sum().sum()}")

    print(f"y_train: {y_train.isnull().sum()}")

    print(f"y_test: {y_test.isnull().sum()}")

    print("\nTraining Target Statistics:")

    print(y_train.describe())

    print("\nTesting Target Statistics:")

    print(y_test.describe())


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("MACHINE LEARNING DATA PREPARATION STARTED")
    print("=" * 70)

    # Load data
    df = load_data()

    # Select features and target
    X, y, timestamps = select_features(df)

    # Chronological split
    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_timestamps,
        test_timestamps
    ) = split_data(X, y, timestamps)

    # Validate datasets
    validate_datasets(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Save datasets
    save_datasets(
        X_train,
        X_test,
        y_train,
        y_test,
        train_timestamps,
        test_timestamps
    )

    print("\n")
    print("=" * 70)
    print("MACHINE LEARNING DATA PREPARATION COMPLETED")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()