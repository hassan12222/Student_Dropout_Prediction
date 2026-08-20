from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for
)

from app.prediction import predict_student

from app.database import (
    save_prediction,
    get_predictions
)


# ============================================================
# BLUEPRINT
# ============================================================

main = Blueprint(
    "main",
    __name__
)


# ============================================================
# HOME PAGE
# ============================================================

@main.route("/")
def index():

    return render_template(
        "index.html"
    )


# ============================================================
# DASHBOARD
# ============================================================

# ============================================================
# DASHBOARD
# ============================================================

@main.route("/dashboard")
def dashboard():

    records = get_predictions()

    # --------------------------------------------------------
    # TOTAL ASSESSMENTS
    # --------------------------------------------------------

    total_predictions = len(records)

    # --------------------------------------------------------
    # PREDICTION COUNTS
    # Dropout / Enrolled / Graduate
    # --------------------------------------------------------

    dropout_count = sum(
        1
        for record in records
        if record["prediction"] == "Dropout"
    )

    enrolled_count = sum(
        1
        for record in records
        if record["prediction"] == "Enrolled"
    )

    graduate_count = sum(
        1
        for record in records
        if record["prediction"] == "Graduate"
    )

    # --------------------------------------------------------
    # RISK COUNTS
    # High / Medium / Low
    # --------------------------------------------------------

    high_risk = sum(
        1
        for record in records
        if record["risk_level"] == "High"
    )

    medium_risk = sum(
        1
        for record in records
        if record["risk_level"] == "Medium"
    )

    low_risk = sum(
        1
        for record in records
        if record["risk_level"] == "Low"
    )

    # --------------------------------------------------------
    # SEND DATA TO DASHBOARD
    # --------------------------------------------------------

    return render_template(
        "dashboard.html",

        records=records,

        # Total
        total_predictions=total_predictions,

        # Prediction outcomes
        dropout_count=dropout_count,
        enrolled_count=enrolled_count,
        graduate_count=graduate_count,

        # Risk levels
        high_risk=high_risk,
        medium_risk=medium_risk,
        low_risk=low_risk
    )


# ============================================================
# PREDICTION FORM
# ============================================================

@main.route(
    "/predict",
    methods=["GET"]
)
def prediction_form():

    return render_template(
        "predict.html"
    )


# ============================================================
# MAKE PREDICTION
# ============================================================

@main.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        # ====================================================
        # STUDENT NAME
        # ====================================================

        student_name = request.form.get(
            "student_name"
        )


        # ====================================================
        # BASIC STUDENT INFORMATION
        # ====================================================

        student_data = {

            "Marital status":
                int(request.form.get(
                    "marital_status"
                )),

            "Application mode":
                int(request.form.get(
                    "application_mode"
                )),

            "Application order":
                int(request.form.get(
                    "application_order"
                )),

            "Course":
                int(request.form.get(
                    "course"
                )),

            "Daytime/evening attendance":
                int(request.form.get(
                    "daytime_attendance"
                )),

            "Previous qualification":
                int(request.form.get(
                    "previous_qualification"
                )),

            "Previous qualification (grade)":
                float(request.form.get(
                    "previous_qualification_grade"
                )),

            "Nacionality":
                int(request.form.get(
                    "nationality"
                )),

            "Mother's qualification":
                int(request.form.get(
                    "mother_qualification"
                )),

            "Father's qualification":
                int(request.form.get(
                    "father_qualification"
                )),

            "Mother's occupation":
                int(request.form.get(
                    "mother_occupation"
                )),

            "Father's occupation":
                int(request.form.get(
                    "father_occupation"
                )),

            "Admission grade":
                float(request.form.get(
                    "admission_grade"
                )),

            "Displaced":
                int(request.form.get(
                    "displaced"
                )),

            "Educational special needs":
                int(request.form.get(
                    "special_needs"
                )),

            "Debtor":
                int(request.form.get(
                    "debtor"
                )),

            "Tuition fees up to date":
                int(request.form.get(
                    "tuition_up_to_date"
                )),

            "Gender":
                int(request.form.get(
                    "gender"
                )),

            "Scholarship holder":
                int(request.form.get(
                    "scholarship_holder"
                )),

            "Age at enrollment":
                int(request.form.get(
                    "age"
                )),

            "International":
                int(request.form.get(
                    "international"
                )),


            # =================================================
            # FIRST SEMESTER
            # =================================================

            "Curricular units 1st sem (credited)":
                int(request.form.get(
                    "sem1_credited"
                )),

            "Curricular units 1st sem (enrolled)":
                int(request.form.get(
                    "sem1_enrolled"
                )),

            "Curricular units 1st sem (evaluations)":
                int(request.form.get(
                    "sem1_evaluations"
                )),

            "Curricular units 1st sem (approved)":
                int(request.form.get(
                    "sem1_approved"
                )),

            "Curricular units 1st sem (grade)":
                float(request.form.get(
                    "sem1_grade"
                )),

            "Curricular units 1st sem (without evaluations)":
                int(request.form.get(
                    "sem1_without_evaluations"
                )),


            # =================================================
            # ECONOMIC INDICATORS
            # =================================================

            "Unemployment rate":
                float(request.form.get(
                    "unemployment_rate"
                )),

            "Inflation rate":
                float(request.form.get(
                    "inflation_rate"
                )),

            "GDP":
                float(request.form.get(
                    "gdp"
                ))
        }


        # ====================================================
        # MAKE PREDICTION
        # ====================================================

        result = predict_student(
            student_data
        )


        # ====================================================
        # SAVE RESULT
        # ====================================================

        save_prediction(

            student_name,

            result["prediction"],

            result["probability"],

            result["risk_level"]
        )


        # ====================================================
        # SHOW RESULT
        # ====================================================

        return render_template(

            "result.html",

            student_name=student_name,

            result=result
        )


    except Exception as e:

        print("\n========================================")
        print("PREDICTION ERROR")
        print("========================================")
        print(e)
        print("========================================\n")

        return render_template(
            "predict.html",
            error=str(e)
        )


# ============================================================
# PREDICTION HISTORY
# ============================================================

@main.route("/history")
def history():

    records = get_predictions()

    return render_template(
        "history.html",
        records=records
    )