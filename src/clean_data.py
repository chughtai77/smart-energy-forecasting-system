import pandas as pd
import numpy as np
from pathlib import Path
import sys


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset locations
RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "household_power_consumption.txt"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "hourly_consumption.csv"

# Minimum valid minute readings per hour for Global_active_power
MIN_VALID_READINGS = 45


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """Load raw dataset with semicolon delimiter and '?' as NA."""
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    df = pd.read_csv(
        filepath,
        sep=";",
        na_values=["?"],
        low_memory=False,
        dtype=str  # Read all as strings first for controlled conversion
    )
    return df


def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Combine Date and Time columns into a single datetime column."""
    # Combine Date and Time columns
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    # Report invalid timestamps
    invalid_count = df["datetime"].isna().sum()
    if invalid_count > 0:
        print(f"WARNING: {invalid_count:,} rows have invalid timestamps and will be dropped.")

    # Drop rows with invalid datetime
    df = df.dropna(subset=["datetime"]).copy()

    return df


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert measurement columns to numeric types."""
    numeric_columns = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def prepare_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, sort chronologically, and set datetime as index."""
    # Remove duplicate timestamps (keep first)
    initial_rows = len(df)
    df = df.drop_duplicates(subset=["datetime"], keep="first")
    dropped_duplicates = initial_rows - len(df)
    if dropped_duplicates > 0:
        print(f"Removed {dropped_duplicates:,} duplicate timestamp(s).")

    # Sort chronologically
    df = df.sort_values("datetime").reset_index(drop=True)

    # Set datetime as index
    df = df.set_index("datetime")

    return df


def analyze_missing_values(df: pd.DataFrame) -> dict:
    """Analyze and report missing values per column."""
    missing_report = {}
    numeric_columns = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3"
    ]

    print("\nMissing values per column:")
    print("-" * 40)

    for col in numeric_columns:
        if col in df.columns:
            missing_count = df[col].isna().sum()
            missing_pct = (missing_count / len(df)) * 100
            missing_report[col] = {"count": int(missing_count), "percentage": missing_pct}
            print(f"  {col}: {missing_count:,} ({missing_pct:.2f}%)")

    return missing_report


def resample_to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample minute-level data to hourly frequency with valid reading counts."""
    numeric_columns = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3"
    ]

    # Resample to hourly frequency and compute mean and count
    hourly_mean = df[numeric_columns].resample("h").mean()
    hourly_count = df[numeric_columns].resample("h").count()

    # Rename count columns
    hourly_count.columns = [f"{col}_valid_count" for col in numeric_columns]

    # Combine mean and count
    hourly_df = pd.concat([hourly_mean, hourly_count], axis=1)

    return hourly_df


def filter_valid_hours(hourly_df: pd.DataFrame, min_readings: int = MIN_VALID_READINGS) -> pd.DataFrame:
    """Filter hours with insufficient valid Global_active_power readings."""
    initial_hours = len(hourly_df)

    # Keep only hours with at least min_readings valid Global_active_power readings
    valid_mask = hourly_df["Global_active_power_valid_count"] >= min_readings
    filtered_df = hourly_df[valid_mask].copy()

    dropped_hours = initial_hours - len(filtered_df)
    print(f"\nHours dropped (insufficient Global_active_power readings < {min_readings}): {dropped_hours:,}")
    print(f"Hours retained: {len(filtered_df):,}")

    return filtered_df


def calculate_hourly_energy(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Hourly_Energy_kWh = mean(Global_active_power) * 1 hour."""
    filtered_df = filtered_df.copy()
    filtered_df["Hourly_Energy_kWh"] = filtered_df["Global_active_power"] * 1.0  # kW * 1 hour = kWh
    return filtered_df


def save_processed_data(df: pd.DataFrame, output_path: Path) -> None:
    """Save processed DataFrame to CSV, creating directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)
    print(f"\nProcessed data saved to: {output_path}")


def print_comprehensive_report(
    raw_rows: int,
    raw_cols: int,
    invalid_timestamps: int,
    duplicates_removed: int,
    missing_report: dict,
    hourly_total: int,
    hours_dropped: int,
    hours_retained: int,
    output_path: Path
) -> None:
    """Print final comprehensive report."""
    print("\n" + "=" * 60)
    print("DATA CLEANING REPORT")
    print("=" * 60)

    print(f"\n1. RAW DATA")
    print(f"   Rows: {raw_rows:,}")
    print(f"   Columns: {raw_cols}")

    print(f"\n2. DATETIME PARSING")
    print(f"   Invalid timestamps dropped: {invalid_timestamps:,}")

    print(f"\n3. DUPLICATE REMOVAL")
    print(f"   Duplicate timestamps removed: {duplicates_removed:,}")

    print(f"\n4. MISSING VALUES (per column)")
    for col, stats in missing_report.items():
        print(f"   {col}: {stats['count']:,} ({stats['percentage']:.2f}%)")

    print(f"\n5. HOURLY RESAMPLING & FILTERING")
    print(f"   Total hourly intervals (before filter): {hourly_total:,}")
    print(f"   Hours dropped (< {MIN_VALID_READINGS} valid readings): {hours_dropped:,}")
    print(f"   Hours retained: {hours_retained:,}")

    print(f"\n6. OUTPUT")
    print(f"   File: {output_path}")
    print(f"   Columns in output: {len(pd.read_csv(output_path).columns)}")

    print("\n" + "=" * 60)
    print("DATA CLEANING COMPLETED SUCCESSFULLY")
    print("=" * 60)


def main():
    """Main data cleaning pipeline."""
    try:
        print("=" * 60)
        print("ELECTRICITY CONSUMPTION DATA CLEANING PIPELINE")
        print("=" * 60)

        # Step 1: Load raw data
        print("\nLoading raw dataset...")
        raw_df = load_raw_data(RAW_DATA_FILE)
        raw_rows, raw_cols = raw_df.shape
        print(f"Loaded {raw_rows:,} rows x {raw_cols} columns")

        # Step 2: Parse datetime
        print("\nParsing datetime...")
        initial_len = len(raw_df)
        df = parse_datetime(raw_df)
        invalid_timestamps = initial_len - len(df)

        # Step 3: Convert numeric columns
        print("Converting measurement columns to numeric...")
        df = convert_numeric_columns(df)

        # Step 4: Prepare timeseries (deduplicate, sort, set index)
        print("Preparing timeseries (deduplicate, sort, index)...")
        df = prepare_timeseries(df)
        duplicates_removed = initial_len - invalid_timestamps - len(df)

        # Step 5: Analyze missing values
        print("Analyzing missing values...")
        missing_report = analyze_missing_values(df)

        # Step 6: Resample to hourly
        print("\nResampling to hourly frequency...")
        hourly_df = resample_to_hourly(df)
        hourly_total = len(hourly_df)

        # Step 7: Filter valid hours
        print("Filtering hours with insufficient valid readings...")
        filtered_df = filter_valid_hours(hourly_df)
        hours_dropped = hourly_total - len(filtered_df)
        hours_retained = len(filtered_df)

        # Step 8: Calculate hourly energy
        print("Calculating hourly energy consumption...")
        final_df = calculate_hourly_energy(filtered_df)

        # Step 9: Save processed data
        save_processed_data(final_df, OUTPUT_FILE)

        # Step 10: Print comprehensive report
        print_comprehensive_report(
            raw_rows=raw_rows,
            raw_cols=raw_cols,
            invalid_timestamps=invalid_timestamps,
            duplicates_removed=duplicates_removed,
            missing_report=missing_report,
            hourly_total=hourly_total,
            hours_dropped=hours_dropped,
            hours_retained=hours_retained,
            output_path=OUTPUT_FILE
        )

    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Unexpected error during data cleaning: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()