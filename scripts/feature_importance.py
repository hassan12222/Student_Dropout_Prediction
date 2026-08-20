import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/best_model_pipeline.pkl"

OUTPUT_PATH = "data/processed"

TOP_N = 15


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
# GET FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(model):

    # Get preprocessing component

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    # Get Random Forest

    classifier = model.named_steps[
        "model"
    ]

    # Get transformed feature names

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    # Get importance values

    importances = (
        classifier.feature_importances_
    )

    # Create dataframe

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": importances

    })

    # Sort

    importance_df = (
        importance_df
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return importance_df


# ============================================================
# DISPLAY TOP FEATURES
# ============================================================

def display_top_features(
    importance_df
):

    print("\n")
    print("=" * 70)
    print("TOP IMPORTANT FEATURES")
    print("=" * 70)

    top_features = (
        importance_df
        .head(TOP_N)
    )

    for index, row in top_features.iterrows():

        print(
            f"{index + 1}. "
            f"{row['Feature']} "
            f"-> "
            f"{row['Importance']:.6f}"
        )


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    importance_df
):

    os.makedirs(
        OUTPUT_PATH,
        exist_ok=True
    )

    output_file = os.path.join(
        OUTPUT_PATH,
        "feature_importance.csv"
    )

    importance_df.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nFeature importance saved to:"
    )

    print(
        output_file
    )


# ============================================================
# CREATE VISUALIZATION
# ============================================================

def create_visualization(
    importance_df
):

    top_features = (
        importance_df
        .head(TOP_N)
        .sort_values(
            by="Importance"
        )
    )

    plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.xlabel(
        "Feature Importance"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Top 15 Features - Random Forest"
    )

    plt.tight_layout()

    output_file = os.path.join(
        OUTPUT_PATH,
        "feature_importance.png"
    )

    plt.savefig(
        output_file,
        dpi=300
    )

    plt.show()

    print(
        f"\nFeature importance chart saved to:"
    )

    print(
        output_file
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("STUDENT DROPOUT PREDICTION")
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    print(
        "\nFinal model loaded successfully."
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance_df = (
        get_feature_importance(
            model
        )
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    display_top_features(
        importance_df
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_feature_importance(
        importance_df
    )

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    create_visualization(
        importance_df
    )

    print("\n")
    print("=" * 70)
    print("FEATURE IMPORTANCE ANALYSIS COMPLETED")
    print("=" * 70)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()