import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/Data.csv"
MODEL_PATH = "models"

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
# FEATURE CONFIGURATION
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
# PREPROCESSOR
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
# CREATE MODELS
# ============================================================

def create_models():

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE
            )
    }

    return models


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("STUDENT DROPOUT PREDICTION")
    print("IMPROVED MODEL COMPARISON")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = load_data()

    df = clean_column_names(df)

    # --------------------------------------------------------
    # X and y
    # --------------------------------------------------------

    X = df.drop(
        columns=["Target"]
    )

    y = df["Target"]

    # --------------------------------------------------------
    # Train/Test Split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y
    )

    print(
        "\nTraining samples:",
        len(X_train)
    )

    print(
        "Testing samples:",
        len(X_test)
    )

    # --------------------------------------------------------
    # Preprocessor
    # --------------------------------------------------------

    preprocessor = create_preprocessor()

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = create_models()

    results = []

    best_model = None
    best_model_name = None

    # We will prioritize Dropout Recall
    # while still considering overall F1.

    best_score = -1

    # --------------------------------------------------------
    # Train models
    # --------------------------------------------------------

    for model_name, model in models.items():

        print("\n")
        print("-" * 70)
        print(f"Training: {model_name}")
        print("-" * 70)

        pipeline = Pipeline(

            steps=[

                (
                    "preprocessor",
                    preprocessor
                ),

                (
                    "model",
                    model
                )
            ]
        )

        # Train

        pipeline.fit(
            X_train,
            y_train
        )

        # Predict

        predictions = pipeline.predict(
            X_test
        )

        # Overall metrics

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        weighted_precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        weighted_recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        # Per-class metrics

        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

        dropout_recall = report[
            "Dropout"
        ]["recall"]

        enrolled_recall = report[
            "Enrolled"
        ]["recall"]

        graduate_recall = report[
            "Graduate"
        ]["recall"]

        print(
            f"Accuracy          : {accuracy:.4f}"
        )

        print(
            f"Weighted Precision : {weighted_precision:.4f}"
        )

        print(
            f"Weighted Recall    : {weighted_recall:.4f}"
        )

        print(
            f"Weighted F1        : {weighted_f1:.4f}"
        )

        print(
            f"Macro F1           : {macro_f1:.4f}"
        )

        print(
            f"Dropout Recall     : {dropout_recall:.4f}"
        )

        print(
            f"Enrolled Recall    : {enrolled_recall:.4f}"
        )

        print(
            f"Graduate Recall    : {graduate_recall:.4f}"
        )

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        results.append({

            "Model": model_name,

            "Accuracy": accuracy,

            "Weighted Precision":
                weighted_precision,

            "Weighted Recall":
                weighted_recall,

            "Weighted F1":
                weighted_f1,

            "Macro F1":
                macro_f1,

            "Dropout Recall":
                dropout_recall,

            "Enrolled Recall":
                enrolled_recall,

            "Graduate Recall":
                graduate_recall
        })

        # ----------------------------------------------------
        # Select best model
        # ----------------------------------------------------
        #
        # We prioritize Dropout Recall.
        # Weighted F1 is used as a secondary factor.
        #
        # Score = 70% Dropout Recall
        #       + 30% Weighted F1
        #

        selection_score = macro_f1

        if selection_score > best_score:

         best_score = selection_score

    best_model = pipeline

    best_model_name = model_name

    # ========================================================
    # RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        results
    )

    print("\n")
    print("=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    os.makedirs(
        MODEL_PATH,
        exist_ok=True
    )

    results_df.to_csv(
        os.path.join(
            MODEL_PATH,
            "improved_model_comparison.csv"
        ),
        index=False
    )

    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    best_model_path = os.path.join(
        MODEL_PATH,
        "best_model_pipeline.pkl"
    )

    joblib.dump(
        best_model,
        best_model_path
    )

    print("\n")
    print("=" * 70)
    print("SELECTED MODEL")
    print("=" * 70)

    print(
        f"Best Model: {best_model_name}"
    )

    print(
        f"Selection Score: {best_score:.4f}"
    )

    print(
        f"\nSaved to: {best_model_path}"
    )

    print("\n")
    print("=" * 70)
    print("IMPROVED MODEL TRAINING COMPLETED")
    print("=" * 70)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()