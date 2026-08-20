import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/Data.csv"
OUTPUT_PATH = "data/processed"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    """
    Load the original dataset.
    """

    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Dataset not found at: {DATA_PATH}")
        return None

    df = pd.read_csv(DATA_PATH, sep=";")

    print("Dataset loaded successfully.")

    return df


# ============================================================
# BASIC INFORMATION
# ============================================================

def basic_information(df):

    print("\n" + "=" * 60)
    print("BASIC DATASET INFORMATION")
    print("=" * 60)

    print("\nDataset Shape:")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nColumn Names:")

    for number, column in enumerate(df.columns, start=1):
        print(f"{number}. {repr(column)}")

    print("\nData Types:")
    print(df.dtypes)

def clean_column_names(df):

    df.columns = (
        df.columns
        .str.strip()
        .str.replace(r"\t", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )

    return df

# ============================================================
# MISSING VALUES
# ============================================================

def missing_value_analysis(df):

    print("\n" + "=" * 60)
    print("MISSING VALUE ANALYSIS")
    print("=" * 60)

    missing = df.isnull().sum()

    missing_percentage = (
        df.isnull().sum() / len(df) * 100
    ).round(2)

    missing_table = pd.DataFrame({
        "Missing Values": missing,
        "Percentage": missing_percentage
    })

    missing_table = missing_table[
        missing_table["Missing Values"] > 0
    ]

    if missing_table.empty:

        print("\nNo missing values found.")

    else:

        print("\nColumns containing missing values:")
        print(missing_table)


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

def duplicate_analysis(df):

    print("\n" + "=" * 60)
    print("DUPLICATE ANALYSIS")
    print("=" * 60)

    duplicates = df.duplicated().sum()

    print(f"\nDuplicate rows: {duplicates}")


# ============================================================
# TARGET ANALYSIS
# ============================================================

def target_analysis(df):

    print("\n" + "=" * 60)
    print("TARGET ANALYSIS")
    print("=" * 60)

    if "Target" not in df.columns:

        print("ERROR: Target column not found.")

        return

    print("\nTarget Classes:")
    print(df["Target"].unique())

    print("\nTarget Counts:")
    print(df["Target"].value_counts())

    print("\nTarget Percentages:")

    percentages = (
        df["Target"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print(percentages)

    # Create visualization

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Target"
    )

    plt.title("Student Academic Outcome Distribution")
    plt.xlabel("Academic Outcome")
    plt.ylabel("Number of Students")

    plt.tight_layout()

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    plt.savefig(
        os.path.join(
            OUTPUT_PATH,
            "target_distribution.png"
        )
    )

    plt.show()


# ============================================================
# NUMERICAL SUMMARY
# ============================================================

def numerical_summary(df):

    print("\n" + "=" * 60)
    print("NUMERICAL SUMMARY")
    print("=" * 60)

    print(
        df.describe().T
    )


# ============================================================
# UNIQUE VALUES
# ============================================================

def unique_values_analysis(df):

    print("\n" + "=" * 60)
    print("UNIQUE VALUES")
    print("=" * 60)

    unique_table = pd.DataFrame({
        "Column": df.columns,
        "Unique Values": [
            df[column].nunique()
            for column in df.columns
        ]
    })

    print(unique_table.to_string(index=False))


# ============================================================
# CATEGORICAL VALUE ANALYSIS
# ============================================================

def categorical_analysis(df):

    print("\n" + "=" * 60)
    print("CATEGORICAL FEATURE ANALYSIS")
    print("=" * 60)

    categorical_columns = [
        "Marital status",
        "Application mode",
        "Application order",
        "Course",
        "Daytime/evening attendance",
        "Previous qualification",
        "Nacionality",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International"
    ]

    for column in categorical_columns:

        if column in df.columns:

            print("\n" + "-" * 50)
            print(column)
            print("-" * 50)

            print(df[column].value_counts())


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("STUDENT DROPOUT PREDICTION")
    print("DATA ANALYSIS")
    print("=" * 60)

    df = load_data()

    if df is None:
        return

    df = clean_column_names(df)

    basic_information(df)

    missing_value_analysis(df)

    duplicate_analysis(df)

    target_analysis(df)

    numerical_summary(df)

    unique_values_analysis(df)

    categorical_analysis(df)

    print("\n" + "=" * 60)
    print("DATA ANALYSIS COMPLETED")
    print("=" * 60)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()