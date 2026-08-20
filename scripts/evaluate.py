import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/Data.csv"

MODEL_PATH = "models/best_model_pipeline.pkl"

OUTPUT_PATH = "data/processed"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        sep=";"
    )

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
# LOAD MODEL
# ============================================================

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(
        MODEL_PATH
    )

    return model


# ============================================================
# PREPARE TEST DATA
# ============================================================

def prepare_test_data(df):

    X = df.drop(
        columns=["Target"]
    )

    y = df["Target"]

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y
    )

    return X_test, y_test


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def generate_classification_report(
    y_test,
    predictions
):

    print("\n")
    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print(report)

    return report


# ============================================================
# CONFUSION MATRIX
# ============================================================

def generate_confusion_matrix(
    y_test,
    predictions
):

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[
            "Dropout",
            "Enrolled",
            "Graduate"
        ]
    )

    print("\n")
    print("=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)

    print(
        pd.DataFrame(
            cm,
            index=[
                "Actual Dropout",
                "Actual Enrolled",
                "Actual Graduate"
            ],
            columns=[
                "Predicted Dropout",
                "Predicted Enrolled",
                "Predicted Graduate"
            ]
        )
    )

    # Visualization

    plt.figure(
        figsize=(8, 6)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Dropout",
            "Enrolled",
            "Graduate"
        ],
        yticklabels=[
            "Dropout",
            "Enrolled",
            "Graduate"
        ]
    )

    plt.title(
        "Confusion Matrix - Random Forest"
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    plt.tight_layout()

    os.makedirs(
        OUTPUT_PATH,
        exist_ok=True
    )

    plt.savefig(
        os.path.join(
            OUTPUT_PATH,
            "confusion_matrix.png"
        )
    )

    plt.show()


# ============================================================
# MODEL ACCURACY
# ============================================================

def calculate_accuracy(
    y_test,
    predictions
):

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n")
    print("=" * 60)
    print("MODEL ACCURACY")
    print("=" * 60)

    print(
        f"Accuracy: {accuracy:.4f}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("STUDENT DROPOUT PREDICTION")
    print("MODEL EVALUATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_data()

    df = clean_column_names(df)

    # --------------------------------------------------------
    # Load trained model
    # --------------------------------------------------------

    model = load_model()

    print(
        "\nBest model loaded successfully."
    )

    # --------------------------------------------------------
    # Prepare test data
    # --------------------------------------------------------

    X_test, y_test = prepare_test_data(
        df
    )

    print(
        f"Test samples: {len(X_test)}"
    )

    # --------------------------------------------------------
    # Make predictions
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    calculate_accuracy(
        y_test,
        predictions
    )

    generate_classification_report(
        y_test,
        predictions
    )

    generate_confusion_matrix(
        y_test,
        predictions
    )

    print("\n")
    print("=" * 60)
    print("MODEL EVALUATION COMPLETED")
    print("=" * 60)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()