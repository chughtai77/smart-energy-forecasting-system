import sqlite3
import pandas as pd
from pathlib import Path
import sys


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Database location
DB_FILE = PROJECT_ROOT / "data" / "processed" / "energy_data.db"

# Processed CSV location
CSV_FILE = PROJECT_ROOT / "data" / "processed" / "hourly_consumption.csv"


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Create and return a SQLite connection with row_factory set to sqlite3.Row."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def create_table(conn: sqlite3.Connection) -> None:
    """Create the hourly_consumption table with all 16 columns."""
    cursor = conn.cursor()

    create_table_sql = """
    CREATE TABLE IF NOT EXISTS hourly_consumption (
        datetime TEXT PRIMARY KEY,
        Global_active_power REAL,
        Global_reactive_power REAL,
        Voltage REAL,
        Global_intensity REAL,
        Sub_metering_1 REAL,
        Sub_metering_2 REAL,
        Sub_metering_3 REAL,
        Global_active_power_valid_count INTEGER,
        Global_reactive_power_valid_count INTEGER,
        Voltage_valid_count INTEGER,
        Global_intensity_valid_count INTEGER,
        Sub_metering_1_valid_count INTEGER,
        Sub_metering_2_valid_count INTEGER,
        Sub_metering_3_valid_count INTEGER,
        Hourly_Energy_kWh REAL
    )
    """

    cursor.execute(create_table_sql)

    # Create index on datetime for faster queries (datetime is already PRIMARY KEY which is indexed)
    # But we'll add an explicit index for clarity and potential composite queries
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_datetime ON hourly_consumption(datetime)
    """)

    conn.commit()
    print("  Table 'hourly_consumption' created/verified with 16 columns")
    print("  Index on datetime created/verified")


def load_processed_data(conn: sqlite3.Connection, csv_path: Path) -> int:
    """Load data from CSV into database using INSERT OR IGNORE for duplicate-safe upsert."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Read CSV
    df = pd.read_csv(csv_path)

    # Ensure datetime column is string for SQLite
    df['datetime'] = df['datetime'].astype(str)

    # Prepare data for insertion
    columns = [
        'datetime',
        'Global_active_power',
        'Global_reactive_power',
        'Voltage',
        'Global_intensity',
        'Sub_metering_1',
        'Sub_metering_2',
        'Sub_metering_3',
        'Global_active_power_valid_count',
        'Global_reactive_power_valid_count',
        'Voltage_valid_count',
        'Global_intensity_valid_count',
        'Sub_metering_1_valid_count',
        'Sub_metering_2_valid_count',
        'Sub_metering_3_valid_count',
        'Hourly_Energy_kWh'
    ]

    # Verify all columns exist
    missing_cols = [c for c in columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in CSV: {missing_cols}")

    data_tuples = [tuple(row[col] for col in columns) for _, row in df.iterrows()]

    # Insert with INSERT OR IGNORE (skips duplicates on PRIMARY KEY)
    placeholders = ', '.join(['?'] * len(columns))
    insert_sql = f"""
        INSERT OR IGNORE INTO hourly_consumption ({', '.join(columns)})
        VALUES ({placeholders})
    """

    cursor = conn.cursor()

    # Batch insert for performance
    batch_size = 1000
    rows_inserted = 0

    for i in range(0, len(data_tuples), batch_size):
        batch = data_tuples[i:i + batch_size]
        cursor.executemany(insert_sql, batch)
        rows_inserted += cursor.rowcount

    conn.commit()

    print(f"  Rows in CSV: {len(df):,}")
    print(f"  Rows inserted (new): {rows_inserted:,}")
    print(f"  Rows skipped (duplicates): {len(df) - rows_inserted:,}")

    return rows_inserted


def validate_database(conn: sqlite3.Connection) -> dict:
    """Run validation queries and return results."""
    cursor = conn.cursor()
    results = {}

    # 1. Total row count
    cursor.execute("SELECT COUNT(*) FROM hourly_consumption")
    results['total_rows'] = cursor.fetchone()[0]

    # 2. Date range
    cursor.execute("SELECT MIN(datetime), MAX(datetime) FROM hourly_consumption")
    min_date, max_date = cursor.fetchone()
    results['date_range'] = (min_date, max_date)

    # 3. NULL counts per column
    columns = [
        'Global_active_power', 'Global_reactive_power', 'Voltage',
        'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3',
        'Global_active_power_valid_count', 'Global_reactive_power_valid_count',
        'Voltage_valid_count', 'Global_intensity_valid_count',
        'Sub_metering_1_valid_count', 'Sub_metering_2_valid_count',
        'Sub_metering_3_valid_count', 'Hourly_Energy_kWh'
    ]

    null_counts = {}
    for col in columns:
        cursor.execute(f"SELECT COUNT(*) FROM hourly_consumption WHERE {col} IS NULL")
        null_counts[col] = cursor.fetchone()[0]
    results['null_counts'] = null_counts

    # 4. Sample rows (first 3)
    cursor.execute("SELECT * FROM hourly_consumption ORDER BY datetime LIMIT 3")
    results['sample_rows'] = cursor.fetchall()

    # 5. Basic statistics on Hourly_Energy_kWh
    cursor.execute("""
        SELECT MIN(Hourly_Energy_kWh), MAX(Hourly_Energy_kWh), AVG(Hourly_Energy_kWh)
        FROM hourly_consumption
        WHERE Hourly_Energy_kWh IS NOT NULL
    """)
    min_energy, max_energy, avg_energy = cursor.fetchone()
    results['energy_stats'] = {
        'min': min_energy,
        'max': max_energy,
        'avg': avg_energy
    }

    return results


def print_validation_report(results: dict) -> None:
    """Print formatted validation report."""
    print("\n" + "=" * 60)
    print("DATABASE VALIDATION REPORT")
    print("=" * 60)

    print(f"\n1. TOTAL ROWS")
    print(f"   {results['total_rows']:,} records")

    print(f"\n2. DATE RANGE")
    print(f"   From: {results['date_range'][0]}")
    print(f"   To:   {results['date_range'][1]}")

    print(f"\n3. NULL COUNTS PER COLUMN")
    print("-" * 40)
    for col, count in results['null_counts'].items():
        status = "OK" if count == 0 else f"WARNING: {count} NULLs"
        print(f"   {col}: {count:,} ({status})")

    print(f"\n4. SAMPLE ROWS (first 3)")
    print("-" * 40)
    for i, row in enumerate(results['sample_rows'], 1):
        print(f"   Row {i}: {dict(row)}")

    print(f"\n5. ENERGY STATISTICS (Hourly_Energy_kWh)")
    print("-" * 40)
    stats = results['energy_stats']
    print(f"   Min: {stats['min']:.4f} kWh")
    print(f"   Max: {stats['max']:.4f} kWh")
    print(f"   Avg: {stats['avg']:.4f} kWh")

    print("\n" + "=" * 60)
    print("VALIDATION COMPLETED")
    print("=" * 60)


def main():
    """Main database initialization pipeline."""
    try:
        print("=" * 60)
        print("SQLITE DATABASE INITIALIZATION PIPELINE")
        print("=" * 60)

        # Ensure database directory exists
        DB_FILE.parent.mkdir(parents=True, exist_ok=True)

        # Step 1: Get connection
        print("\n1. Connecting to database...")
        conn = get_connection(DB_FILE)
        print(f"   Database: {DB_FILE}")

        # Step 2: Create table
        print("\n2. Creating table...")
        create_table(conn)

        # Step 3: Load processed data
        print("\n3. Loading processed data from CSV...")
        rows_inserted = load_processed_data(conn, CSV_FILE)

        # Step 4: Validate database
        print("\n4. Validating database...")
        validation_results = validate_database(conn)
        print_validation_report(validation_results)

        # Close connection
        conn.close()
        print(f"\nDatabase connection closed.")
        print(f"Database file: {DB_FILE}")

    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Unexpected error during database initialization: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()