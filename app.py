from pathlib import Path
import re
import math

import joblib
import pandas as pd

from flask import Flask, render_template, request


# ==================================================
# 1. FLASK CONFIGURATION
# ==================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "MODEL"

app.config["SECRET_KEY"] = "paisabazaar-credit-score-local-app"


# ==================================================
# 2. LOAD TRAINED MODELS
# ==================================================

new_model_path = MODEL_DIR / "new_customer_credit_score_model.joblib"

existing_model_path = (
    MODEL_DIR / "existing_customer_next_month_model.joblib"
)

if not new_model_path.exists():
    raise FileNotFoundError(f"Model not found: {new_model_path}")

if not existing_model_path.exists():
    raise FileNotFoundError(f"Model not found: {existing_model_path}")


new_customer_model = joblib.load(new_model_path)
existing_customer_model = joblib.load(existing_model_path)

print("Both trained models loaded successfully!")


# ==================================================
# 3. MODEL FEATURE CONFIGURATION
# ==================================================

FEATURES = list(new_customer_model.feature_names_in_)

EXISTING_FEATURES = list(
    existing_customer_model.feature_names_in_
)

if FEATURES != EXISTING_FEATURES:
    raise ValueError(
        "Feature mismatch between the two trained models."
    )

preprocessor = new_customer_model.named_steps["preprocessor"]

NUMERIC_COLUMNS = list(
    preprocessor.transformers_[0][2]
)

CATEGORICAL_COLUMNS = list(
    preprocessor.transformers_[1][2]
)


# ==================================================
# 4. CATEGORICAL OPTIONS FROM TRAINED MODEL
# ==================================================

categorical_pipeline = (
    preprocessor.named_transformers_["cat"]
)

categorical_encoder = (
    categorical_pipeline.named_steps["encoder"]
)

CATEGORY_OPTIONS = {
    column: [
        str(category)
        for category in categories
    ]
    for column, categories in zip(
        CATEGORICAL_COLUMNS,
        categorical_encoder.categories_
    )
}


# ==================================================
# 5. LOAN FEATURE CONFIGURATION
# ==================================================

LOAN_TYPES = {
    "auto_loan": "Auto Loan",
    "credit_builder_loan": "Credit-Builder Loan",
    "personal_loan": "Personal Loan",
    "debt_consolidation_loan": "Debt Consolidation Loan",
    "student_loan": "Student Loan",
    "payday_loan": "Payday Loan",
    "mortgage_loan": "Mortgage Loan",
    "home_equity_loan": "Home Equity Loan"
}

LOAN_STATUS_FEATURES = [
    "Loan_No_Data",
    "Loan_Not_Specified"
]

AVAILABLE_LOAN_OPTIONS = list(LOAN_TYPES.values()) + [
    "No Data",
    "Not Specified"
]


# ==================================================
# 6. PREPARE FORM INFORMATION
# ==================================================

FORM_NUMERIC_COLUMNS = [
    column
    for column in NUMERIC_COLUMNS
    if column not in LOAN_TYPES
    and column not in LOAN_STATUS_FEATURES
]


def get_form_context(customer_type, error=None):
    return {
        "customer_type": customer_type,
        "numeric_columns": FORM_NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "category_options": CATEGORY_OPTIONS,
        "error": error
    }

# ==================================================
# 7. LOAN FEATURE ENGINEERING
# ==================================================

def create_loan_features(selected_loans):

    loan_text = " ".join(selected_loans)

    loan_features = {}

    for feature, loan_name in LOAN_TYPES.items():

        loan_features[feature] = int(
            re.search(
                re.escape(loan_name),
                loan_text,
                flags=re.IGNORECASE
            ) is not None
        )

    loan_features["Loan_No_Data"] = int(
        "No Data" in selected_loans
    )

    loan_features["Loan_Not_Specified"] = int(
        "Not Specified" in selected_loans
    )

    return loan_features


# ==================================================
# 8. VALIDATE CUSTOMER INPUT
# ==================================================

def validate_customer_input(form):

    input_data = {}

    # Numerical input validation
    for column in FORM_NUMERIC_COLUMNS:

        value = form.get(column, "").strip()

        if not value:
            raise ValueError(
                f"Please enter {column.replace('_', ' ')}."
            )

        try:
            numeric_value = float(value)

        except ValueError:
            raise ValueError(
                f"{column.replace('_', ' ')} must be a valid number."
            )

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{column.replace('_', ' ')} must be a finite number."
            )

        input_data[column] = numeric_value

    # Categorical input validation
    for column in CATEGORICAL_COLUMNS:

        value = form.get(column, "").strip()

        if not value:
            raise ValueError(
                f"Please select {column.replace('_', ' ')}."
            )

        if value not in CATEGORY_OPTIONS[column]:
            raise ValueError(
                f"Invalid selection for {column.replace('_', ' ')}."
            )

        input_data[column] = value

    # Loan selection validation
    selected_loans = form.getlist("loan_types")

    invalid_loans = [
        loan for loan in selected_loans
        if loan not in AVAILABLE_LOAN_OPTIONS
    ]

    if invalid_loans:
        raise ValueError("Invalid loan type selected.")

    if len(selected_loans) != len(set(selected_loans)):
        raise ValueError("Duplicate loan selection detected.")

    status_selected = any(
        loan in ["No Data", "Not Specified"]
        for loan in selected_loans
    )

    actual_loan_selected = any(
        loan in LOAN_TYPES.values()
        for loan in selected_loans
    )

    if status_selected and actual_loan_selected:
        raise ValueError(
            "Select actual loan types OR No Data/Not Specified, not both."
        )

    # Add engineered loan features
    input_data.update(
        create_loan_features(selected_loans)
    )

    # Build dataframe in exact training order
    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    if input_df.isnull().any().any():
        raise ValueError("Input contains missing feature values.")

    return input_df


# ==================================================
# 9. HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template("index.html")


# ==================================================
# 10. CUSTOMER PREDICTION ROUTE
# ==================================================

@app.route("/predict/<customer_type>", methods=["GET", "POST"])
def predict(customer_type):

    if customer_type not in ["new", "existing"]:
        return "Invalid prediction type.", 404

    if request.method == "GET":

        return render_template(
            "prediction_form.html",
            **get_form_context(customer_type)
        )

    try:

        # Validate and prepare customer data
        input_df = validate_customer_input(request.form)

        # Select the correct trained model
        if customer_type == "new":

            model = new_customer_model

            prediction_title = "New Customer Credit Score"

        else:

            model = existing_customer_model

            prediction_title = (
                "Existing Customer Next-Month Credit Score"
            )

        # Generate prediction
        prediction = model.predict(input_df)[0]

        # Generate class probabilities
        probabilities = model.predict_proba(input_df)[0]

        probability_results = {
            class_name: round(
                float(probability) * 100, 2
            )
            for class_name, probability in zip(
                model.classes_,
                probabilities
            )
        }

        # Display prediction result
        return render_template(
            "result.html",
            prediction=prediction,
            probabilities=probability_results,
            prediction_title=prediction_title
        )

    except ValueError as error:

        return render_template(
            "prediction_form.html",
            **get_form_context(
                customer_type,
                error=str(error)
            )
        ), 400

    except Exception:

        app.logger.exception(
            "Unexpected error during credit score prediction."
        )

        return (
            "An unexpected error occurred during prediction. "
            "Please check the application logs.",
            500
        )


# ==================================================
# 11. ERROR HANDLERS
# ==================================================

@app.errorhandler(404)
def page_not_found(error):

    return "Page not found.", 404


@app.errorhandler(500)
def internal_server_error(error):

    return "Internal server error. Please try again.", 500


# ==================================================
# 12. RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )