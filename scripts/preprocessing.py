import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/Data.csv"
PROCESSED_PATH = "data/processed"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        sep=";"
    )

    print("Dataset loaded successfully.")

    return df


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

def clean_column_names(df):

    df.columns = (
        df.columns
        .str.strip()
        .str.replace(r"\t", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )

    return df


# ============================================================
# DEFINE FEATURES
# ============================================================

def get_feature_columns():

    categorical_features = [

        "Marital status",
        "Application mode",
        "Application order",
        "Course",
        "Previous qualification",
        "Nacionality",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation"
    ]

    numerical_features = [

        "Previous qualification (grade)",
        "Admission grade",
        "Age at enrollment",

        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",

        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",

        "Unemployment rate",
        "Inflation rate",
        "GDP"
    ]

    binary_features = [

        "Daytime/evening attendance",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International"
    ]

    return (
        categorical_features,
        numerical_features,
        binary_features
    )


# ============================================================
# CHECK FEATURES
# ============================================================

def check_features(df):

    (
        categorical_features,
        numerical_features,
        binary_features
    ) = get_feature_columns()

    all_features = (
        categorical_features
        + numerical_features
        + binary_features
    )

    missing_features = [
        column
        for column in all_features
        if column not in df.columns
    ]

    if missing_features:

        print("\nWARNING: The following features are missing:")

        for column in missing_features:
            print("-", column)

        raise ValueError(
            "Feature configuration does not match dataset."
        )

    print("\nAll required features found.")


# ============================================================
# CREATE X AND Y
# ============================================================

def split_features_target(df):

    X = df.drop(
        columns=["Target"]
    )

    y = df["Target"]

    return X, y


# ============================================================
# CREATE PREPROCESSOR
# ============================================================

def create_preprocessor():

    (
        categorical_features,
        numerical_features,
        binary_features
    ) = get_feature_columns()

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            ),

            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),

            (
                "binary",
                "passthrough",
                binary_features
            )
        ]
    )

    return preprocessor


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

def save_processed_data(X_train, X_test, y_train, y_test):

    os.makedirs(
        PROCESSED_PATH,
        exist_ok=True
    )

    X_train.to_csv(
        os.path.join(
            PROCESSED_PATH,
            "X_train.csv"
        ),
        index=False
    )

    X_test.to_csv(
        os.path.join(
            PROCESSED_PATH,
            "X_test.csv"
        ),
        index=False
    )

    y_train.to_csv(
        os.path.join(
            PROCESSED_PATH,
            "y_train.csv"
        ),
        index=False
    )

    y_test.to_csv(
        os.path.join(
            PROCESSED_PATH,
            "y_test.csv"
        ),
        index=False
    )

    print("\nProcessed datasets saved successfully.")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("STUDENT DROPOUT PREDICTION")
    print("PREPROCESSING")
    print("=" * 60)

    # Load

    df = load_data()

    # Clean columns

    df = clean_column_names(df)

    # Check features

    check_features(df)

    # Split X and y

    X, y = split_features_target(df)

    print("\nFeature shape:")
    print(X.shape)

    print("\nTarget shape:")
    print(y.shape)

    # Train/test split

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_data(X, y)

    print("\nTrain/Test Split:")

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Testing samples:",
        len(X_test)
    )

    # Target distribution

    print("\nTraining Target Distribution:")

    print(
        y_train.value_counts()
    )

    print("\nTesting Target Distribution:")

    print(
        y_test.value_counts()
    )

    # Create preprocessor

    preprocessor = create_preprocessor()

    print("\nPreprocessing pipeline created successfully.")

    # Save raw split data

    save_processed_data(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING SETUP COMPLETED")
    print("=" * 60)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()