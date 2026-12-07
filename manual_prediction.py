import pandas as pd
import streamlit as st

from shared import (
    REPAYMENT_FEATURES,
    explain_customer,
    get_bundle,
    get_demo_customer,
    load_table,
    predict_default,
    prediction_results,
    shap_verification_result,
    show_download,
    show_shap_verification,
    validate_inputs,
)


def render():

    st.title("Manual customer prediction")

    st.write(

        "Enter a customer profile using the dataset's "

        "original units."

    )

    st.caption(

        "The form starts with an existing demonstration "

        "customer's values. You can change any predictor "

        "to test another profile."

    )

    bundle = get_bundle()

    models = bundle["models"]

    threshold = float(bundle["threshold"])

    features = bundle["features"]

    demo = load_table(
        "demo_customers.csv"
    )

    # ========================================================
    # 1. Select initial form values
    # ========================================================

    template_id = st.selectbox(

        "Choose a customer profile to initialise the form",

        sorted(demo["ID"].tolist()),

        index=sorted(demo["ID"].tolist()).index(

            int(demo.iloc[0]["ID"])

        ),

        key="manual_template_customer"

    )

    template_customer, _ = get_demo_customer(
        template_id
    )

    defaults = template_customer.iloc[0]

    entered = {}

    # Use customer-specific widget keys so changing the
    # template loads that customer's original values.

    with st.form(
        f"manual_customer_form_{template_id}"
    ):

        # ====================================================
        # 2. Customer details
        # ====================================================

        st.subheader("Customer details")

        left, right = st.columns(2)

        with left:

            entered["LIMIT_BAL"] = st.number_input(

                "Credit limit, NT$",

                min_value=1.0,

                value=float(defaults["LIMIT_BAL"]),

                step=1000.0,

                key=f"manual_{template_id}_LIMIT_BAL"

            )

            entered["AGE"] = st.number_input(

                "Age in whole years",

                min_value=1,

                value=int(defaults["AGE"]),

                step=1,

                key=f"manual_{template_id}_AGE"

            )

        with right:

            for feature in [

                "SEX",

                "EDUCATION",

                "MARRIAGE"

            ]:

                labels = bundle[
                    "demographic_labels"
                ][feature]

                labels = {

                    int(code): label

                    for code, label in labels.items()

                }

                codes = sorted(labels)

                default_code = int(
                    defaults[feature]
                )

                if default_code not in codes:

                    codes.append(default_code)

                    codes.sort()

                entered[feature] = st.selectbox(

                    feature,

                    codes,

                    index=codes.index(default_code),

                    format_func=lambda code, mapping=labels: (

                        f"{code}: "

                        f"{mapping.get(code, 'Other recorded code')}"

                    ),

                    key=f"manual_{template_id}_{feature}"

                )

        # ====================================================
        # 3. Repayment status
        # ====================================================

        st.subheader("Repayment status")

        st.caption(

            "PAY_0 represents September and PAY_2 represents "

            "August. Codes 1–9 indicate months of payment "

            "delay. Codes -2, -1 and 0 are retained as "

            "distinct categories."

        )

        repayment_widgets = st.columns(3)

        repayment_codes = list(
            range(-2, 10)
        )

        for position, feature in enumerate(
            REPAYMENT_FEATURES
        ):

            entered[feature] = repayment_widgets[

                position % 3

            ].selectbox(

                feature,

                repayment_codes,

                index=repayment_codes.index(

                    int(defaults[feature])

                ),

                key=f"manual_{template_id}_{feature}"

            )

        # ====================================================
        # 4. Monthly bill amounts
        # ====================================================

        with st.expander(

            "Monthly bill amounts, NT$",

            expanded=True

        ):

            bill_widgets = st.columns(3)

            for position, feature in enumerate(

                bundle["bill_features"]

            ):

                entered[feature] = bill_widgets[

                    position % 3

                ].number_input(

                    feature,

                    value=float(defaults[feature]),

                    step=100.0,

                    key=f"manual_{template_id}_{feature}"

                )

        # ====================================================
        # 5. Monthly payment amounts
        # ====================================================

        with st.expander(

            "Monthly payment amounts, NT$",

            expanded=True

        ):

            payment_widgets = st.columns(3)

            for position, feature in enumerate(

                bundle["payment_features"]

            ):

                entered[feature] = payment_widgets[

                    position % 3

                ].number_input(

                    feature,

                    min_value=0.0,

                    value=float(defaults[feature]),

                    step=100.0,

                    key=f"manual_{template_id}_{feature}"

                )

        submitted = st.form_submit_button(

            "Predict default risk"

        )

    # ========================================================
    # 6. Preserve the submitted customer profile
    # ========================================================

    if submitted:

        st.session_state["manual_submitted_profile"] = (

            entered.copy()

        )

        st.session_state["manual_submitted_template"] = (

            template_id

        )

    submitted_profile = st.session_state.get(

        "manual_submitted_profile"

    )

    submitted_template = st.session_state.get(

        "manual_submitted_template"

    )

    if (

        submitted_profile is None

        or submitted_template != template_id

    ):

        st.caption(

            "Submit the form to generate predictions "

            "for the selected profile."

        )

        return

    # ========================================================
    # 7. Validate inputs and generate predictions
    # ========================================================

    try:

        submitted_data = pd.DataFrame(

            [submitted_profile]

        ).loc[:, features]

        customer, input_warnings = validate_inputs(

            submitted_data

        )

        for message in input_warnings:

            st.warning(message)

        result = prediction_results(

            customer

        )

        result["Threshold"] = threshold

    except (ValueError, TypeError) as error:

        st.error(

            f"Manual input rejected: {error}"

        )

        return

    # ========================================================
    # 8. Display predicted outcomes
    # ========================================================

    st.subheader("Predicted outcome")

    st.caption(

        f"An estimated probability of {threshold:.2%} "

        "or higher is classified as Default. A lower "

        "probability is classified as Non-default."

    )

    columns = st.columns(
        len(models)
    )

    for column, model_name in zip(
        columns,
        models
    ):

        probability = float(

            result[
                f"{model_name}_probability"
            ].iloc[0]

        )

        predicted_default = int(

            result[
                f"{model_name}_predicted_default"
            ].iloc[0]

        )

        outcome = (

            "Default"

            if predicted_default == 1

            else "Non-default"

        )

        result[
            f"{model_name}_predicted_outcome"
        ] = outcome

        with column:

            st.markdown(

                f"**{model_name.replace('_', ' ')}**"

            )

            st.metric(

                "Estimated default probability",

                f"{probability:.2%}"

            )

            if predicted_default == 1:

                st.warning(

                    "Predicted outcome: Default"

                )

            else:

                st.info(

                    "Predicted outcome: Non-default"

                )

    # ========================================================
    # 9. Display and export precise numerical results
    # ========================================================

    st.subheader("Detailed prediction results")

    probability_config = {

        f"{model_name}_probability":

            st.column_config.NumberColumn(

                f"{model_name.replace('_', ' ')} probability",

                format="%.10f"

            )

        for model_name in models

    }

    st.dataframe(

        result,

        hide_index=True,

        column_config=probability_config

    )

    show_download(

        result,

        "manual_prediction.csv",

        "manual_download"

    )

    with st.expander(

        "View submitted and validated predictor values"

    ):

        input_comparison = pd.DataFrame({

            "Feature": features,

            "Submitted_value": [

                submitted_data.iloc[0][feature]

                for feature in features

            ],

            "Validated_value": [

                customer.iloc[0][feature]

                for feature in features

            ]

        })

        st.dataframe(

            input_comparison,

            hide_index=True

        )

    show_download(

        submitted_data,

        "manual_submitted_input.csv",

        "manual_input_download"

    )

    show_download(

        customer,

        "manual_validated_input.csv",

        "manual_validated_download"

    )

    st.caption(

        "The template customer ID only identifies the original "

        "form values. Edited profiles are new hypothetical "

        "inputs and must not be treated as the original "

        "recorded customer."

    )

    # ========================================================
    # 10. Generate a SHAP explanation
    # ========================================================

    st.subheader("What influenced this prediction?")

    selected_model = st.selectbox(

        "Choose a model to explain",

        list(models),

        format_func=lambda name: name.replace("_", " "),

        key="manual_shap_model",

    )

    try:

        explanation, reconstructed = explain_customer(

            models[selected_model],

            customer

        )

    except ValueError as error:

        st.error(

            f"Could not generate the SHAP explanation: {error}"

        )

        return

    # Match encoded features to the original form fields.

    feature_names = set(
        features
    )

    source_fields = [

        name

        if name in feature_names

        else name.rsplit("_", 1)[0]

        for name in explanation["Feature"]

    ]

    explanation_table = explanation[

        [

            "Feature",

            "SHAP_contribution",

            "SHAP_magnitude_share_pct"

        ]

    ].copy()

    explanation_table.insert(

        1,

        "Entered value",

        [

            submitted_profile.get(field)

            for field in source_fields

        ]

    )

    explanation_table.insert(

        2,

        "Validated value",

        [

            customer.iloc[0][field]

            if field in customer.columns

            else None

            for field in source_fields

        ]

    )

    st.bar_chart(

        explanation_table.set_index(

            "Feature"

        )[["SHAP_contribution"]]

    )

    st.dataframe(

        explanation_table,

        hide_index=True,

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

        }

    )

    st.caption(

        "Positive contributions push the model's default "

        "estimate higher. Negative contributions push it "

        "lower. Each percentage represents a feature's "

        "share of the total absolute SHAP contribution."

    )

    st.caption(

        "The table shows the 15 largest contributions by "

        "magnitude. Encoded categories may appear on "

        "separate rows for the same original predictor."

    )

    show_download(

        explanation_table,

        f"manual_{selected_model}_shap.csv",

        "manual_shap_download"

    )

    # ========================================================
    # 11. Verify SHAP reconstruction
    # ========================================================

    actual_probability = predict_default(

        models[selected_model],

        customer

    )

    shap_check = shap_verification_result(

        selected_model,

        actual_probability,

        reconstructed

    )

    show_shap_verification(
        shap_check
    )

    show_download(

        shap_check,

        f"manual_{selected_model}_shap_check.csv",

        "manual_shap_check_download"

    )

    st.warning(

        "The predictions and explanations describe model "

        "behaviour. They do not establish causal effects "

        "or determine lending approval or rejection."

    )