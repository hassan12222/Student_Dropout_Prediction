import os
import joblib
import pandas as pd


# ============================================================
# MODEL CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "early_warning_model.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Early-warning model not found at:\n{MODEL_PATH}"
    )


model = joblib.load(
    MODEL_PATH
)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_student(student_data):

    """
    Receives student information as a dictionary,
    converts it into a DataFrame and performs
    prediction using the trained early-warning model.
    """

    # --------------------------------------------------------
    # Convert dictionary to DataFrame
    # --------------------------------------------------------

    input_data = pd.DataFrame(
        [student_data]
    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = model.predict(
        input_data
    )[0]


    # --------------------------------------------------------
    # Prediction Probabilities
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        input_data
    )[0]

    classes = model.classes_


    # --------------------------------------------------------
    # Create Probability Dictionary
    # --------------------------------------------------------

    probability_dict = {}

    for class_name, probability in zip(
        classes,
        probabilities
    ):

        probability_dict[class_name] = round(
            float(probability) * 100,
            2
        )


    # --------------------------------------------------------
    # Predicted Probability
    # --------------------------------------------------------

    predicted_probability = probability_dict[
        prediction
    ]


    # --------------------------------------------------------
    # Risk Level
    # --------------------------------------------------------

    if prediction == "Dropout":

        if predicted_probability >= 70:

            risk_level = "High"

        elif predicted_probability >= 50:

            risk_level = "Medium"

        else:

            risk_level = "Low"


    elif prediction == "Enrolled":

        if predicted_probability >= 70:

            risk_level = "Medium"

        elif predicted_probability >= 50:

            risk_level = "Medium"

        else:

            risk_level = "High"


    else:

        risk_level = "Low"


    # --------------------------------------------------------
    # Recommendation
    # --------------------------------------------------------

    if prediction == "Dropout":

        recommendation = (
            "The student may require academic and/or "
            "financial support. An academic advisor "
            "should review the student's situation."
        )


    elif prediction == "Enrolled":

        recommendation = (
            "The student is currently predicted to remain "
            "enrolled. Continued academic monitoring "
            "and support are recommended."
        )


    else:

        recommendation = (
            "The student is predicted to graduate. "
            "Continue regular academic monitoring."
        )


    # --------------------------------------------------------
    # Return Result
    # --------------------------------------------------------

    return {

        "prediction": prediction,

        "probability": predicted_probability,

        "probabilities": probability_dict,

        "risk_level": risk_level,

        "recommendation": recommendation
    }