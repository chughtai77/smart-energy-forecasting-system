import pandas as pd
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "household_power_consumption.txt"

print("=" * 60)
print("ELECTRICITY CONSUMPTION DATASET INSPECTION")
print("=" * 60)

# Check whether dataset exists
if not DATA_FILE.exists():
    print("ERROR: Dataset file not found!")
    print(f"Expected location: {DATA_FILE}")
    exit()

print("\nLoading dataset...")

# Load dataset
df = pd.read_csv(
    DATA_FILE,
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("\nDataset loaded successfully!")

# Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("-" * 40)
print(f"Number of rows: {df.shape[0]:,}")
print(f"Number of columns: {df.shape[1]}")

# Column names
print("\n2. COLUMN NAMES")
print("-" * 40)

for column in df.columns:
    print(column)

# Data types
print("\n3. DATA TYPES")
print("-" * 40)
print(df.dtypes)

# Missing values
print("\n4. MISSING VALUES")
print("-" * 40)

missing_values = df.isnull().sum()

for column, count in missing_values.items():
    print(f"{column}: {count:,}")

# First records
print("\n5. FIRST 5 RECORDS")
print("-" * 40)
print(df.head())

# Statistical information
print("\n6. STATISTICAL SUMMARY")
print("-" * 40)
print(df.describe())

# Last records
print("\n7. LAST 5 RECORDS")
print("-" * 40)
print(df.tail())

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)