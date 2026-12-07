import numpy as np
import pandas as pd
import streamlit as st

from shared import (
    PROBABILITY_TOLERANCE,
    explain_customer,
    get_bundle,
    get_demo_customer,
    load_table,
    predict_default,
    shap_verification_result,
    show_customer_source,
    show_download,
    show_shap_verification,
)


def render():

    st.title("Customer prediction")

    st.caption(

        "The demonstration dataset contains the original "

        "held-out test customers and selected development-set "

        "case studies. Selecting a customer does not "

        "retrain either model."

    )

    bundle = get_bundle()

    models = bundle["models"]

    threshold = float(bundle["threshold"])

    demo = load_table(
        "demo_customers.csv"
    )

    # ========================================================
    # 1. Select a demonstration customer
    # ========================================================

    customer_id = st.selectbox(

        "Select a demonstration customer ID",

        sorted(demo["ID"].tolist()),

        key="customer_prediction_id"

    )

    source = show_customer_source(
        customer_id
    )

    customer, selected = get_demo_customer(
        customer_id
    )

    actual = int(
        selected["DEFAULT"]
    )

    actual_label = (

        "Default"

        if actual == 1

        else "Non-default"

    )

    # ========================================================
    # 2. Display recorded customer information
    # ========================================================

    st.subheader("Recorded customer information")

    with st.expander(
        "View the 23 predictor values"
    ):

        st.dataframe(

            customer.T.rename(

                columns={
                    customer.index[0]: "Value"
                }

            )

        )

    st.caption(

        "Financial amounts use the dataset's original "

        "NT dollar units."

    )

    st.info(

        f"Recorded outcome: {actual_label}. "

        "This outcome is shown for demonstration "

        "and is excluded from the model predictors."

    )

    st.caption(

        f"Fixed research decision threshold: "

        f"{threshold:.2f} ({threshold:.2%})."

    )

    # ========================================================
    # 3. Compare both fitted models
    # ========================================================

    st.subheader("Model comparison")

    prediction_rows = []

    columns = st.columns(
        len(models)
    )

    for column, (model_name, model) in zip(
        columns,
        models.items()
    ):

        probability = predict_default(
            model,
            customer
        )

        predicted_class = int(
            probability >= threshold
        )

        predicted_label = (

            "Default"

            if predicted_class == 1

            else "Non-default"

        )

        classification = (

            "Flagged for review"

            if predicted_class == 1

            else "Below the review threshold"

        )

        column.metric(

            model_name.replace("_", " "),

            f"{probability:.2%}"

        )

        column.write(

            f"Predicted outcome: {predicted_label}"

        )

        column.caption(
            classification
        )

        prediction_rows.append({

            "ID": customer_id,

            "Data_source": source,

            "Model": model_name,

            "Actual_default": actual,

            "Actual_outcome": actual_label,

            "Default_probability": probability,

            "Threshold": threshold,

            "Predicted_default": predicted_class,

            "Predicted_outcome": predicted_label,

        })

    prediction_table = pd.DataFrame(
        prediction_rows
    )

    # ========================================================
    # 4. Display precise numerical predictions
    # ========================================================

    st.subheader("Detailed numerical prediction results")

    st.dataframe(

        prediction_table,

        hide_index=True,

        column_config={

            "Default_probability":
                st.column_config.NumberColumn(

                    "Default probability",

                    format="%.10f"

                ),

            "Threshold":
                st.column_config.NumberColumn(

                    "Decision threshold",

                    format="%.2f"

                ),

        }

    )

    show_download(

        prediction_table,

        "customer_prediction.csv",

        "prediction_download"

    )

    # ========================================================
    # 5. Compare development case studies with notebook evidence
    # ========================================================

    if source == "Development case study":

        st.subheader(
            "Comparison with notebook verification evidence"
        )

        reference = load_table(
            "case_study_verification.csv"
        )

        reference = reference.loc[

            reference["Customer ID"].eq(
                customer_id
            )

        ].copy()

        verification_rows = []

        for row in prediction_rows:

            model_name = row["Model"]

            matching = reference.loc[

                reference["Model"].eq(
                    model_name
                )

            ]

            if len(matching) != 1:

                raise ValueError(

                    f"Missing or duplicate notebook evidence "

                    f"for customer {customer_id}, "

                    f"model {model_name}."

                )

            notebook_row = matching.iloc[0]

            notebook_probability = float(

                notebook_row["Notebook probability"]

            )

            notebook_class = int(

                notebook_row["Notebook classification"]

            )

            streamlit_probability = float(

                row["Default_probability"]

            )

            streamlit_class = int(

                row["Predicted_default"]

            )

            difference = abs(

                streamlit_probability

                - notebook_probability

            )

            probability_pass = (

                np.isfinite(difference)

                and difference <= PROBABILITY_TOLERANCE

            )

            classification_pass = (

                notebook_class == streamlit_class

            )

            threshold_pass = np.isclose(

                float(notebook_row["Decision threshold"]),

                threshold,

                rtol=0,

                atol=1e-12

            )

            outcome_pass = (

                int(notebook_row["Actual outcome"])

                == actual

            )

            overall_pass = (

                probability_pass

                and classification_pass

                and threshold_pass

                and outcome_pass

            )

            verification_rows.append({

                "Customer_ID": customer_id,

                "Data_source": source,

                "Model": model_name,

                "Notebook_probability": notebook_probability,

                "Streamlit_probability": streamlit_probability,

                "Absolute_difference": difference,

                "Probability_tolerance": PROBABILITY_TOLERANCE,

                "Notebook_classification": notebook_class,

                "Streamlit_classification": streamlit_class,

                "Probability_verification": (

                    "PASS" if probability_pass else "FAIL"

                ),

                "Classification_verification": (

                    "PASS" if classification_pass else "FAIL"

                ),

                "Threshold_verification": (

                    "PASS" if threshold_pass else "FAIL"

                ),

                "Recorded_outcome_verification": (

                    "PASS" if outcome_pass else "FAIL"

                ),

                "Overall_verification": (

                    "PASS" if overall_pass else "FAIL"

                ),

            })

        verification_table = pd.DataFrame(

            verification_rows

        )

        st.dataframe(

            verification_table,

            hide_index=True,

            column_config={

                "Notebook_probability":
                    st.column_config.NumberColumn(
                        format="%.10f"
                    ),

                "Streamlit_probability":
                    st.column_config.NumberColumn(
                        format="%.10f"
                    ),

                "Absolute_difference":
                    st.column_config.NumberColumn(
                        format="%.10e"
                    ),

                "Probability_tolerance":
                    st.column_config.NumberColumn(
                        format="%.2e"
                    ),

            }

        )

        if verification_table[
            "Overall_verification"
        ].eq("PASS").all():

            st.success(

                "Streamlit predictions agree with the saved "

                "notebook evidence for both model configurations."

            )

        else:

            st.error(

                "One or more notebook comparison checks failed."

            )

        show_download(

            verification_table,

            f"customer_{customer_id}_verification.csv",

            "customer_verification_download"

        )

    # ========================================================
    # 6. Individual SHAP explanation
    # ========================================================

    st.subheader("Individual SHAP explanation")

    selected_model = st.selectbox(

        "Choose the model to explain",

        list(models),

        format_func=lambda name: name.replace("_", " "),

        key="customer_shap_model"

    )

    try:

        explanation, reconstructed = explain_customer(

            models[selected_model],

            customer

        )

    except ValueError as error:

        st.error(

            f"SHAP explanation verification failed: {error}"

        )

        return

    selected_probability = predict_default(

        models[selected_model],

        customer

    )

    st.metric(

        "Predicted default probability",

        f"{selected_probability:.2%}"

    )

    chart_data = explanation.set_index(

        "Feature"

    )[["SHAP_contribution"]].rename(

        columns={

            "SHAP_contribution":
                "SHAP contribution (log-odds)"

        }

    )

    st.bar_chart(
        chart_data
    )

    st.dataframe(

        explanation[

            [

                "Feature",

                "SHAP_contribution",

                "SHAP_magnitude_share_pct",

            ]

        ],

        column_config={

            "SHAP_contribution":
                st.column_config.NumberColumn(

                    "SHAP contribution (log-odds)",

                    format="%.6f"

                ),

            "SHAP_magnitude_share_pct":
                st.column_config.NumberColumn(

                    "Share of total SHAP magnitude (%)",

                    format="%.2f"

                ),

        },

        hide_index=True

    )

    st.caption(

        "Positive SHAP values push the model's default "

        "estimate higher. Negative values push it lower. "

        "The percentage column shows each encoded feature's "

        "share of the total absolute SHAP contribution."

    )

    st.caption(

        "The chart and table show the 15 largest contributions "

        "by magnitude. Features outside the top 15 account "

        "for any remaining share."

    )

    show_download(

        explanation,

        f"customer_{customer_id}_{selected_model}_shap.csv",

        "customer_shap_download"

    )

    # ========================================================
    # 7. SHAP reconstruction verification
    # ========================================================

    shap_check = shap_verification_result(

        selected_model,

        selected_probability,

        reconstructed

    )

    shap_check.insert(

        0,

        "Customer_ID",

        customer_id

    )

    shap_check.insert(

        1,

        "Data_source",

        source

    )

    show_shap_verification(
        shap_check
    )

    show_download(

        shap_check,

        f"customer_{customer_id}_{selected_model}_shap_check.csv",

        "customer_shap_check_download"

    )

    st.warning(

        "SHAP explains model behaviour. It does not "

        "establish that a feature causes default. "

        "Predicted outcomes are not lending decisions."

    )