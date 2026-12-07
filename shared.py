from pathlib import Path
import json

import cloudpickle
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from scipy.special import expit


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"

REPAYMENT_FEATURES = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

PROBABILITY_TOLERANCE = 1e-6

SHAP_ATOL = 1e-5
SHAP_RTOL = 1e-5


# ============================================================
# 1. Load exported artifacts
# ============================================================

def artifact_path(filename):

    path = ARTIFACT_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing exported file: {path}"
        )

    return path


@st.cache_resource
def get_bundle():

    # Load only the trusted model bundle
    # exported from the notebook.

    with artifact_path("model_bundle.pkl").open("rb") as file:
        return cloudpickle.load(file)


@st.cache_data
def load_table(filename):

    return pd.read_csv(
        artifact_path(filename),
        float_precision="round_trip"
    )


@st.cache_data
def load_input_policy():

    with artifact_path("input_policy.json").open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# 2. Customer source identification
# ============================================================

def get_customer_source(customer_id):

    sources = load_table("customer_sources.csv")

    selected = sources.loc[
        sources["ID"].eq(customer_id),
        "DATA_SOURCE"
    ]

    if len(selected) != 1:
        raise ValueError(
            f"Expected one dataset source record "
            f"for customer {customer_id}."
        )

    source = selected.iloc[0]

    valid_sources = [
        "Held-out test",
        "Development case study"
    ]

    if source not in valid_sources:
        raise ValueError(
            f"Unexpected customer source: {source}"
        )

    return source


def show_customer_source(customer_id):

    source = get_customer_source(customer_id)

    st.caption(f"Customer ID: {customer_id}")

    st.caption(f"Dataset source: {source}")

    if source == "Development case study":

        st.info(
            "This customer belongs to the development dataset "
            "and is included for demonstration and explainability "
            "purposes. This record is excluded from the independent "
            "held-out test evaluation."
        )

    else:

        st.caption(
            "This customer belongs to the independent "
            "held-out test dataset."
        )

    return source


# ============================================================
# 3. Retrieve exported customer records
# ============================================================

def get_demo_customer(customer_id):

    demo = load_table("demo_customers.csv")

    features = get_bundle()["features"]

    selected = demo.loc[
        demo["ID"].eq(customer_id)
    ].copy()

    if len(selected) != 1:

        raise ValueError(
            f"Expected one record for customer "
            f"{customer_id}, but found {len(selected)}."
        )

    # Preserve the verified notebook predictor values.
    # Do not repeat external-input transformations.

    customer = selected.loc[:, features].copy()

    customer = customer.apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(
        customer.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "The exported customer contains invalid "
            "predictor values."
        )

    return customer, selected.iloc[0]


def select_demo_customer(key):

    demo = load_table("demo_customers.csv")

    customer_id = st.selectbox(
        "Select a demonstration customer",
        sorted(demo["ID"].tolist()),
        key=key
    )

    customer, _ = get_demo_customer(customer_id)

    show_customer_source(customer_id)

    return customer_id, customer


# ============================================================
# 4. Prediction functions
# ============================================================

def predict_default(model, customer):

    """Return the default probability for one customer."""

    default_position = list(
        model.classes_
    ).index(1)

    probability = float(
        model.predict_proba(customer)[
            0,
            default_position
        ]
    )

    if not np.isfinite(probability):

        raise ValueError(
            "The model returned a non-finite probability."
        )

    if not 0 <= probability <= 1:

        raise ValueError(
            "The model returned a probability outside [0, 1]."
        )

    return probability


def prediction_results(data):

    """Return both models' probabilities and classifications."""

    bundle = get_bundle()

    threshold = float(bundle["threshold"])

    features = bundle["features"]

    predictors = data.loc[:, features]

    result = pd.DataFrame(
        index=predictors.index
    )

    for model_name, model in bundle["models"].items():

        default_position = list(
            model.classes_
        ).index(1)

        probabilities = model.predict_proba(
            predictors
        )[:, default_position].astype(float)

        if not np.isfinite(probabilities).all():

            raise ValueError(
                f"Non-finite probabilities from {model_name}."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):

            raise ValueError(
                f"Invalid probability range from {model_name}."
            )

        result[f"{model_name}_probability"] = (
            probabilities
        )

        result[f"{model_name}_predicted_default"] = (

            probabilities >= threshold

        ).astype(int)

    return result


# ============================================================
# 5. Validate externally supplied customer inputs
# ============================================================

def validate_inputs(data):

    """
    Validate predictors and apply the notebook's
    education grouping.
    """

    bundle = get_bundle()

    features = bundle["features"]

    policy = load_input_policy()

    if data.empty:

        raise ValueError(
            "The input contains no customer records."
        )

    if data.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names were found."
        )

    missing = [

        feature

        for feature in features

        if feature not in data.columns

    ]

    if missing:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    # Select predictors in training order.
    # Exclude ID, DEFAULT and other non-model fields.

    clean = data.loc[:, features].copy()

    try:

        clean = clean.apply(
            pd.to_numeric,
            errors="raise"
        )

    except (ValueError, TypeError) as error:

        raise ValueError(
            "All predictor values must be numeric. "
            "Use the original dataset category codes."
        ) from error

    if not np.isfinite(
        clean.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Predictors cannot contain missing or infinite values."
        )

    allowed_demographics = {

        "SEX": {1, 2},

        "EDUCATION": {0, 1, 2, 3, 4, 5, 6},

        "MARRIAGE": {0, 1, 2, 3},

    }

    for feature, allowed in allowed_demographics.items():

        if not clean[feature].isin(allowed).all():

            raise ValueError(
                f"Invalid {feature} code. "
                f"Allowed codes: {sorted(allowed)}"
            )

    for feature in REPAYMENT_FEATURES:

        if not clean[feature].isin(
            range(-2, 10)
        ).all():

            raise ValueError(
                f"{feature} must contain whole-number "
                "codes from -2 to 9."
            )

    if not clean["LIMIT_BAL"].gt(0).all():

        raise ValueError(
            "LIMIT_BAL must be greater than zero."
        )

    if not clean["AGE"].gt(0).all():

        raise ValueError(
            "AGE must be greater than zero."
        )

    if not np.equal(
        clean["AGE"],
        np.floor(clean["AGE"])
    ).all():

        raise ValueError(
            "AGE must contain whole years."
        )

    if not clean[
        bundle["payment_features"]
    ].ge(0).all().all():

        raise ValueError(
            "Payment amounts cannot be negative."
        )

    # Preserve the notebook's education grouping.

    clean["EDUCATION"] = clean["EDUCATION"].replace({

        5: 0,

        6: 0

    })

    warnings = []

    # Check numerical training ranges.

    for feature, limits in policy["numeric_ranges"].items():

        outside = (

            clean[feature].lt(limits["minimum"])

            | clean[feature].gt(limits["maximum"])

        )

        if outside.any():

            warnings.append(

                f"{feature}: {int(outside.sum())} record(s) "

                "outside the observed training range."

            )

    # Check observed categorical training values.

    for feature, observed in policy[
        "categorical_values"
    ].items():

        if not clean[feature].isin(observed).all():

            warnings.append(

                f"{feature}: a permitted code was not "

                "observed during training."

            )

    return clean, warnings


# ============================================================
# 6. SHAP explanation
# ============================================================

def explain_customer(model, customer):

    """
    Return signed Tree SHAP contributions and their
    shares of total absolute contribution magnitude.
    """

    bundle = get_bundle()

    preprocessor = model.named_steps[
        "preprocessing"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    # Preserve the transformed representation used
    # by the original fitted pipeline.

    transformed = preprocessor.transform(
        customer
    )

    encoder = preprocessor.named_transformers_[
        "categorical"
    ]

    transformed_names = (

        bundle["payment_features"]

        + bundle["bill_features"]

        + bundle["other_numerical_features"]

        + list(

            encoder.get_feature_names_out(
                bundle["categorical_features"]
            )

        )

    )

    if transformed.shape[1] != len(
        transformed_names
    ):

        raise ValueError(
            "The transformed feature names "
            "do not match the model."
        )

    booster = classifier.get_booster()

    model_input = xgb.DMatrix(

        transformed,

        missing=classifier.missing,

        feature_names=booster.feature_names

    )

    contributions = booster.predict(

        model_input,

        pred_contribs=True,

        approx_contribs=False

    )[0]

    if not np.isfinite(contributions).all():

        raise ValueError(
            "SHAP returned non-finite contributions."
        )

    # The final position contains the baseline value.

    values = contributions[:-1]

    base_value = contributions[-1]

    reconstructed_probability = float(

        expit(

            float(base_value)

            + np.sum(values, dtype=np.float64)

        )

    )

    actual_probability = predict_default(
        model,
        customer
    )

    # Preserve the original SHAP reconstruction criterion.

    if not np.isclose(

        reconstructed_probability,

        actual_probability,

        atol=SHAP_ATOL,

        rtol=SHAP_RTOL

    ):

        raise ValueError(
            "The explanation did not reconstruct the prediction."
        )

    explanation = pd.DataFrame({

        "Feature": transformed_names,

        "SHAP_contribution": values,

        "Absolute_contribution": np.abs(values),

    })

    # Calculate shares using all transformed features.

    total_magnitude = explanation[
        "Absolute_contribution"
    ].sum()

    if total_magnitude > 0:

        explanation["SHAP_magnitude_share_pct"] = (

            100

            * explanation["Absolute_contribution"]

            / total_magnitude

        )

    else:

        explanation["SHAP_magnitude_share_pct"] = np.nan

    # Display only the 15 largest contributions.

    top_features = explanation.sort_values(

        "Absolute_contribution",

        ascending=False

    ).head(15)

    return top_features, reconstructed_probability


# ============================================================
# 7. SHAP reconstruction verification
# ============================================================

def shap_verification_result(
    model_name,
    model_probability,
    reconstructed_probability
):

    difference = abs(

        model_probability

        - reconstructed_probability

    )

    verification = np.isclose(

        reconstructed_probability,

        model_probability,

        atol=SHAP_ATOL,

        rtol=SHAP_RTOL

    )

    return pd.DataFrame([{

        "Model": model_name,

        "Model_probability": model_probability,

        "SHAP_reconstructed_probability": (
            reconstructed_probability
        ),

        "Absolute_difference": difference,

        "Absolute_tolerance": SHAP_ATOL,

        "Relative_tolerance": SHAP_RTOL,

        "Verification": (
            "PASS" if verification else "FAIL"
        )

    }])


def show_shap_verification(table):

    st.subheader("SHAP reconstruction verification")

    st.dataframe(

        table,

        hide_index=True,

        column_config={

            "Model_probability":
                st.column_config.NumberColumn(
                    "Model probability",
                    format="%.10f"
                ),

            "SHAP_reconstructed_probability":
                st.column_config.NumberColumn(
                    "Reconstructed probability",
                    format="%.10f"
                ),

            "Absolute_difference":
                st.column_config.NumberColumn(
                    "Absolute difference",
                    format="%.10e"
                ),

            "Absolute_tolerance":
                st.column_config.NumberColumn(
                    "Absolute tolerance",
                    format="%.2e"
                ),

            "Relative_tolerance":
                st.column_config.NumberColumn(
                    "Relative tolerance",
                    format="%.2e"
                ),

        }

    )

    if table["Verification"].eq("PASS").all():

        st.success(
            "SHAP reconstruction verification passed."
        )

    else:

        st.error(
            "SHAP reconstruction verification failed."
        )

    st.caption(

        "The reconstruction check uses both absolute "

        "and relative tolerances of 0.00001. "

        "This is separate from the probability agreement "

        "criterion used for exported model predictions."

    )


# ============================================================
# 8. Download tables
# ============================================================

def show_download(table, filename, key):

    st.download_button(

        label=f"Download {filename}",

        data=table.to_csv(

            index=False,

            float_format="%.17g"

        ).encode("utf-8"),

        file_name=filename,

        mime="text/csv",

        key=key

    )