import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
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
            )
    }

    return models


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("STUDENT DROPOUT PREDICTION")
    print("MODEL TRAINING")
    print("=" * 60)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # Clean columns
    # --------------------------------------------------------

    df = clean_column_names(df)

    print("\nDataset shape:", df.shape)

    # --------------------------------------------------------
    # Separate features and target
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
    # Create preprocessor
    # --------------------------------------------------------

    preprocessor = create_preprocessor()

    # --------------------------------------------------------
    # Create models
    # --------------------------------------------------------

    models = create_models()

    results = []

    best_model = None
    best_model_name = None
    best_f1 = -1

    # --------------------------------------------------------
    # Train each model
    # --------------------------------------------------------

    for model_name, model in models.items():

        print("\n" + "-" * 60)
        print(f"Training: {model_name}")
        print("-" * 60)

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

        # Evaluate

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        print(
            f"Accuracy : {metrics['Accuracy']:.4f}"
        )

        print(
            f"Precision: {metrics['Precision']:.4f}"
        )

        print(
            f"Recall   : {metrics['Recall']:.4f}"
        )

        print(
            f"F1 Score : {metrics['F1 Score']:.4f}"
        )

        # Store results

        results.append({

            "Model": model_name,

            "Accuracy":
                metrics["Accuracy"],

            "Precision":
                metrics["Precision"],

            "Recall":
                metrics["Recall"],

            "F1 Score":
                metrics["F1 Score"]
        })

        # Select best model based on F1

        if metrics["F1 Score"] > best_f1:

            best_f1 = metrics["F1 Score"]

            best_model = pipeline

            best_model_name = model_name

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    print("\n")
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    os.makedirs(
        MODEL_PATH,
        exist_ok=True
    )

    results_df.to_csv(
        os.path.join(
            MODEL_PATH,
            "model_comparison.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    best_model_path = os.path.join(
        MODEL_PATH,
        "best_model_pipeline.pkl"
    )

    joblib.dump(
        best_model,
        best_model_path
    )

    print("\n")
    print("=" * 60)
    print("BEST MODEL")
    print("=" * 60)

    print(
        "Model:",
        best_model_name
    )

    print(
        "F1 Score:",
        round(best_f1, 4)
    )

    print(
        "\nModel saved to:"
    )

    print(
        best_model_path
    )

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED")
    print("=" * 60)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()