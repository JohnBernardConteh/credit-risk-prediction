import csv
import io

import numpy as np
import pandas as pd
import streamlit as st

from shared import (
    get_bundle,
    load_table,
    prediction_results,
    show_download,
    validate_inputs,
)


def render():

    st.title("CSV predictions")

    st.write(

        "Upload customer records containing all 23 predictors. "

        "Predictions use the existing fitted pipelines."

    )

    st.caption(

        "Use the original dataset column names and category "

        "codes. Financial amounts must use NT dollars."

    )

    bundle = get_bundle()

    features = bundle["features"]

    threshold = float(bundle["threshold"])

    demo = load_table(
        "demo_customers.csv"
    )

    # ========================================================
    # 1. Provide example CSV templates
    # ========================================================

    st.subheader("Download example customer records")

    template = demo.loc[

        :,

        ["ID"] + features

    ].head(3)

    case_study_ids = [

        452,

        18949,

        21866,

        24466

    ]

    case_template = demo.loc[

        demo["ID"].isin(case_study_ids),

        ["ID"] + features

    ].copy()

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(

            "Download example CSV",

            data=template.to_csv(

                index=False,

                float_format="%.17g"

            ).encode("utf-8"),

            file_name="credit_risk_example.csv",

            mime="text/csv",

            key="csv_example_download"

        )

    with col2:

        st.download_button(

            "Download four dissertation case studies",

            data=case_template.to_csv(

                index=False,

                float_format="%.17g"

            ).encode("utf-8"),

            file_name="dissertation_case_studies.csv",

            mime="text/csv",

            key="csv_cases_download"

        )

    st.caption(

        "The dissertation case studies belong to the "

        "development dataset and are provided for "

        "technical demonstration only."

    )

    # ========================================================
    # 2. Upload customer records
    # ========================================================

    st.subheader("Upload customer CSV")

    uploaded = st.file_uploader(

        "Select a CSV file",

        type=["csv"],

        key="customer_csv_upload"

    )

    if uploaded is None:

        return

    try:

        # ====================================================
        # 3. Check the original CSV structure
        # ====================================================

        text = uploaded.getvalue().decode(
            "utf-8-sig"
        )

        header = next(

            csv.reader(io.StringIO(text)),

            []

        )

        header = [

            name.strip()

            for name in header

        ]

        if not header:

            raise ValueError(
                "The uploaded CSV is empty."
            )

        # Check duplicate headings before pandas renames them.

        if len(header) != len(set(header)):

            raise ValueError(

                "The CSV contains duplicate column headings."

            )

        raw = pd.read_csv(

            io.StringIO(text),

            float_precision="round_trip"

        )

        raw.columns = raw.columns.str.strip()

        if len(raw) > 5000:

            raise ValueError(

                "Upload a maximum of 5,000 records at a time."

            )

        # ====================================================
        # 4. Validate uploaded predictors
        # ====================================================

        clean, input_warnings = validate_inputs(
            raw
        )

        for message in input_warnings:

            st.warning(message)

        ignored = [

            column

            for column in raw.columns

            if column not in features

        ]

        if ignored:

            st.info(

                "Excluded from prediction: "

                + ", ".join(ignored)

            )

        # ====================================================
        # 5. Generate predictions from both models
        # ====================================================

        predictions = prediction_results(
            clean
        )

        # Preserve ID for tracing, but exclude it from prediction.

        if "ID" in raw.columns:

            predictions.insert(

                0,

                "ID",

                raw["ID"].to_numpy()

            )

        predictions.insert(

            0,

            "CSV_record",

            np.arange(
                1,
                len(clean) + 1
            )

        )

        predictions["Threshold"] = threshold

        # Add readable predicted outcomes.

        for model_name in bundle["models"]:

            predictions[
                f"{model_name}_predicted_outcome"
            ] = np.where(

                predictions[
                    f"{model_name}_predicted_default"
                ].eq(1),

                "Default",

                "Non-default"

            )

        # ====================================================
        # 6. Display batch results
        # ====================================================

        st.success(

            f"Predictions completed for "

            f"{len(clean):,} customers."

        )

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "Uploaded records",

            f"{len(raw):,}"

        )

        col2.metric(

            "Predicted records",

            f"{len(predictions):,}"

        )

        col3.metric(

            "Decision threshold",

            f"{threshold:.2f}"

        )

        st.subheader("Detailed batch predictions")

        probability_config = {

            f"{model_name}_probability":

                st.column_config.NumberColumn(

                    f"{model_name.replace('_', ' ')} probability",

                    format="%.10f"

                )

            for model_name in bundle["models"]

        }

        probability_config["Threshold"] = (

            st.column_config.NumberColumn(

                "Decision threshold",

                format="%.2f"

            )

        )

        st.dataframe(

            predictions,

            hide_index=True,

            column_config=probability_config

        )

        show_download(

            predictions,

            "batch_predictions.csv",

            "batch_download"

        )

        # ====================================================
        # 7. Verify batch output structure
        # ====================================================

        expected_probability_columns = [

            f"{model_name}_probability"

            for model_name in bundle["models"]

        ]

        output_count_matches = (

            len(predictions) == len(clean)

        )

        probability_values = predictions[

            expected_probability_columns

        ].to_numpy(dtype=float)

        probabilities_valid = bool(

            np.isfinite(probability_values).all()

            and (probability_values >= 0).all()

            and (probability_values <= 1).all()

        )

        classifications_valid = True

        for model_name in bundle["models"]:

            expected_classes = (

                predictions[
                    f"{model_name}_probability"
                ].to_numpy(dtype=float)

                >= threshold

            ).astype(int)

            observed_classes = predictions[

                f"{model_name}_predicted_default"

            ].to_numpy(dtype=int)

            classifications_valid = (

                classifications_valid

                and np.array_equal(

                    expected_classes,

                    observed_classes

                )

            )

        verification_rows = [

            {

                "Verification_test": "Input validation",

                "Observed_result": "Valid input accepted",

                "Outcome": "PASS"

            },

            {

                "Verification_test": "Output record count",

                "Observed_result": (

                    f"{len(predictions)} of {len(clean)} records"

                ),

                "Outcome": (

                    "PASS"

                    if output_count_matches

                    else "FAIL"

                )

            },

            {

                "Verification_test": "Probability range",

                "Observed_result": (

                    "All probabilities between 0 and 1"

                    if probabilities_valid

                    else "Invalid probability detected"

                ),

                "Outcome": (

                    "PASS"

                    if probabilities_valid

                    else "FAIL"

                )

            },

            {

                "Verification_test": "Threshold consistency",

                "Observed_result": (

                    f"Classifications checked at {threshold:.2f}"

                ),

                "Outcome": (

                    "PASS"

                    if classifications_valid

                    else "FAIL"

                )

            }

        ]

        if "ID" in raw.columns:

            ids_preserved = raw["ID"].reset_index(
                drop=True
            ).equals(

                predictions["ID"].reset_index(
                    drop=True
                )

            )

            verification_rows.append({

                "Verification_test": "Customer ID preservation",

                "Observed_result": (

                    "Input and output IDs match"

                    if ids_preserved

                    else "Input and output IDs differ"

                ),

                "Outcome": (

                    "PASS"

                    if ids_preserved

                    else "FAIL"

                )

            })

        batch_verification = pd.DataFrame(

            verification_rows

        )

        st.subheader("Batch output verification")

        st.dataframe(

            batch_verification,

            hide_index=True

        )

        show_download(

            batch_verification,

            "batch_verification.csv",

            "batch_verification_download"

        )

        if batch_verification[
            "Outcome"
        ].eq("PASS").all():

            st.success(

                "All batch output structure checks passed."

            )

        else:

            st.error(

                "One or more batch verification checks failed."

            )

        st.caption(

            "These checks verify output completeness, probability "

            "ranges and threshold consistency. Independent "

            "comparison with notebook predictions is still "

            "required to verify numerical prediction agreement."

        )

        st.caption(

            "Predicted default = 1 means the model probability "

            "is at or above the research threshold. These "

            "outputs do not establish batch accuracy or "

            "fairness without verified outcomes."

        )

    except (

        ValueError,

        TypeError,

        csv.Error,

        UnicodeDecodeError,

        pd.errors.ParserError,

        pd.errors.EmptyDataError

    ) as error:

        st.error(
            f"CSV input rejected: {error}"
        )