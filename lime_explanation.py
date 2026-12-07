import numpy as np
import pandas as pd
import streamlit as st

from lime.lime_tabular import LimeTabularExplainer

from shared import (
    get_bundle,
    get_customer_source,
    load_table,
    predict_default,
    select_demo_customer,
    show_download,
)


def render():

    st.title("LIME explanation")

    # ========================================================
    # 1. Select a customer and fitted model
    # ========================================================

    customer_id, customer = select_demo_customer(

        "lime_customer"

    )

    source = get_customer_source(
        customer_id
    )

    bundle = get_bundle()

    models = bundle["models"]

    features = bundle["features"]

    model_name = st.selectbox(

        "Choose a model",

        list(models),

        format_func=lambda name: name.replace("_", " "),

        key="lime_model"

    )

    st.caption(

        "This interactive explanation uses the exported "

        "development data as its reference. It is a "

        "separate demonstration and may differ from "

        "the notebook's LIME results."

    )

    # Preserve the original interactive LIME settings.

    seeds = [42, 43, 44]

    number_of_samples = 3000

    number_of_features = 10

    settings = pd.DataFrame([{

        "Customer_ID": customer_id,

        "Data_source": source,

        "Model": model_name,

        "Random_seeds": "42, 43, 44",

        "Neighbourhood_samples": number_of_samples,

        "Requested_features": number_of_features,

        "Discretize_continuous": True,

        "Explained_class": 1

    }])

    with st.expander("LIME configuration"):

        st.dataframe(

            settings,

            hide_index=True

        )

    # ========================================================
    # 2. Generate LIME explanations
    # ========================================================

    result_key = (

        customer_id,

        model_name

    )

    if st.button(

        "Generate LIME explanation",

        key="generate_lime"

    ):

        # Remove stale results before starting a new explanation.

        st.session_state.pop(

            "lime_generated_results",

            None

        )

        try:

            with st.spinner(

                "Generating explanations with three random seeds..."

            ):

                # ============================================
                # 3. Load development reference data
                # ============================================

                reference = load_table(

                    "lime_reference.csv"

                ).loc[:, features]

                categorical = bundle[
                    "categorical_features"
                ]

                encoded_reference = reference.astype(
                    float
                ).copy()

                encoded_customer = customer.astype(
                    float
                ).copy()

                category_values = {}

                categorical_names = {}

                # ============================================
                # 4. Encode categories for LIME
                # ============================================

                for feature in categorical:

                    values = sorted(

                        reference[feature].unique().tolist()

                    )

                    category_values[feature] = np.asarray(
                        values
                    )

                    mapping = {

                        value: position

                        for position, value in enumerate(
                            values
                        )

                    }

                    encoded_reference[feature] = (

                        reference[feature].map(mapping)

                    )

                    encoded_customer[feature] = (

                        customer[feature].map(mapping)

                    )

                    categorical_names[

                        features.index(feature)

                    ] = [

                        str(value)

                        for value in values

                    ]

                if encoded_customer.isna().any().any():

                    raise ValueError(

                        "This customer's category is absent "

                        "from the LIME reference data."

                    )

                model = models[model_name]

                # ============================================
                # 5. Restore original category codes
                # ============================================

                def lime_predict(values):

                    restored = pd.DataFrame(

                        values,

                        columns=features

                    )

                    for feature, original_codes in (

                        category_values.items()

                    ):

                        raw_codes = restored[
                            feature
                        ].to_numpy()

                        if not np.isfinite(
                            raw_codes
                        ).all():

                            raise ValueError(

                                "LIME generated a non-finite "

                                "category code."

                            )

                        codes = np.rint(

                            raw_codes

                        ).astype(int)

                        if (

                            not np.allclose(
                                raw_codes,
                                codes
                            )

                            or (codes < 0).any()

                            or (
                                codes >= len(original_codes)
                            ).any()

                        ):

                            raise ValueError(

                                "LIME generated an invalid category."

                            )

                        restored[feature] = original_codes[
                            codes
                        ]

                    probabilities = model.predict_proba(

                        restored

                    )

                    classes = list(
                        model.classes_
                    )

                    return probabilities[

                        :,

                        [

                            classes.index(0),

                            classes.index(1)

                        ]

                    ]

                # ============================================
                # 6. Generate explanations across three seeds
                # ============================================

                rows = []

                selected_features = []

                first_explanation_table = None

                all_explanation_rows = []

                actual_probability = predict_default(

                    model,

                    customer

                )

                training_array = encoded_reference.to_numpy(

                    dtype=float

                )

                customer_array = encoded_customer.iloc[

                    0

                ].to_numpy(dtype=float)

                categorical_indices = [

                    features.index(feature)

                    for feature in categorical

                ]

                for seed in seeds:

                    explainer = LimeTabularExplainer(

                        training_data=training_array,

                        feature_names=features,

                        class_names=[

                            "Non-default",

                            "Default"

                        ],

                        categorical_features=(
                            categorical_indices
                        ),

                        categorical_names=(
                            categorical_names
                        ),

                        mode="classification",

                        discretize_continuous=True,

                        random_state=seed

                    )

                    explanation = explainer.explain_instance(

                        data_row=customer_array,

                        predict_fn=lime_predict,

                        labels=(1,),

                        num_features=number_of_features,

                        num_samples=number_of_samples

                    )

                    explanation_rows = (

                        explanation.as_list(label=1)

                    )

                    if first_explanation_table is None:

                        first_explanation_table = pd.DataFrame(

                            explanation_rows,

                            columns=[

                                "Condition",

                                "LIME_weight"

                            ]

                        )

                    for condition, weight in explanation_rows:

                        all_explanation_rows.append({

                            "Customer_ID": customer_id,

                            "Data_source": source,

                            "Model": model_name,

                            "Seed": seed,

                            "Condition": condition,

                            "LIME_weight": float(weight)

                        })

                    local_prediction = float(

                        np.asarray(

                            explanation.local_pred

                        ).reshape(-1)[0]

                    )

                    local_r2 = float(

                        explanation.score

                    )

                    probability_gap = abs(

                        actual_probability

                        - local_prediction

                    )

                    if not np.isfinite([

                        local_prediction,

                        local_r2,

                        probability_gap

                    ]).all():

                        raise ValueError(

                            f"Non-finite LIME result for seed {seed}."

                        )

                    selected_features.append({

                        int(index)

                        for index, _ in explanation.local_exp[1]

                    })

                    rows.append({

                        "Customer_ID": customer_id,

                        "Data_source": source,

                        "Model": model_name,

                        "Seed": seed,

                        "Local_R2": local_r2,

                        "Model_probability": actual_probability,

                        "Surrogate_probability": local_prediction,

                        "Absolute_probability_gap": (

                            probability_gap

                        ),

                        "Selected_features": len(

                            selected_features[-1]

                        )

                    })

                # ============================================
                # 7. Calculate feature stability
                # ============================================

                overlap_rows = []

                for first, second in [

                    (0, 1),

                    (0, 2),

                    (1, 2)

                ]:

                    intersection = (

                        selected_features[first]

                        & selected_features[second]

                    )

                    union = (

                        selected_features[first]

                        | selected_features[second]

                    )

                    overlap = (

                        len(intersection) / len(union)

                        if union

                        else np.nan

                    )

                    overlap_rows.append({

                        "Customer_ID": customer_id,

                        "Data_source": source,

                        "Model": model_name,

                        "Seed_pair": (

                            f"{seeds[first]} / {seeds[second]}"

                        ),

                        "Shared_features": len(
                            intersection
                        ),

                        "Unique_features": len(
                            union
                        ),

                        "Feature_Jaccard_overlap": overlap,

                    })

                fidelity = pd.DataFrame(
                    rows
                )

                overlap_table = pd.DataFrame(

                    overlap_rows

                )

                all_explanations = pd.DataFrame(

                    all_explanation_rows

                )

                # ============================================
                # 8. Preserve generated results
                # ============================================

                st.session_state[
                    "lime_generated_results"
                ] = {

                    "key": result_key,

                    "first_explanation": (
                        first_explanation_table
                    ),

                    "all_explanations": (
                        all_explanations
                    ),

                    "fidelity": fidelity,

                    "overlap": overlap_table,

                    "settings": settings,

                }

        except (ValueError, TypeError) as error:

            st.error(

                f"LIME explanation failed: {error}"

            )

            return

    # ========================================================
    # 9. Retrieve the stored explanation results
    # ========================================================

    saved = st.session_state.get(

        "lime_generated_results"

    )

    if saved is None or saved["key"] != result_key:

        st.caption(

            "Click Generate LIME explanation to calculate "

            "results for the selected customer and model."

        )

        return

    explanation_table = saved[
        "first_explanation"
    ]

    fidelity = saved[
        "fidelity"
    ]

    overlap_table = saved[
        "overlap"
    ]

    # ========================================================
    # 10. Display the first explanation
    # ========================================================

    st.subheader("Explanation from seed 42")

    st.dataframe(

        explanation_table,

        hide_index=True,

        column_config={

            "LIME_weight":

                st.column_config.NumberColumn(

                    "LIME weight",

                    format="%.8f"

                )

        }

    )

    st.bar_chart(

        explanation_table.set_index(

            "Condition"

        )[["LIME_weight"]]

    )

    show_download(

        saved["all_explanations"],

        f"lime_{customer_id}_{model_name}_weights.csv",

        "lime_weights_download"

    )

    # ========================================================
    # 11. Display local fidelity results
    # ========================================================

    st.subheader("Local fidelity across seeds")

    st.dataframe(

        fidelity,

        hide_index=True,

        column_config={

            "Local_R2":

                st.column_config.NumberColumn(

                    "Local R²",

                    format="%.8f"

                ),

            "Model_probability":

                st.column_config.NumberColumn(

                    "Model probability",

                    format="%.10f"

                ),

            "Surrogate_probability":

                st.column_config.NumberColumn(

                    "Surrogate estimate",

                    format="%.10f"

                ),

            "Absolute_probability_gap":

                st.column_config.NumberColumn(

                    "Absolute probability gap",

                    format="%.10f"

                ),

        }

    )

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "Mean local R²",

        f"{fidelity['Local_R2'].mean():.4f}"

    )

    col2.metric(

        "Mean probability gap",

        f"{fidelity['Absolute_probability_gap'].mean():.6f}"

    )

    col3.metric(

        "Maximum probability gap",

        f"{fidelity['Absolute_probability_gap'].max():.6f}"

    )

    show_download(

        fidelity,

        f"lime_{customer_id}_{model_name}_fidelity.csv",

        "lime_fidelity_download"

    )

    # ========================================================
    # 12. Display selected-feature overlap
    # ========================================================

    st.subheader("Selected-feature overlap")

    st.dataframe(

        overlap_table,

        hide_index=True,

        column_config={

            "Feature_Jaccard_overlap":

                st.column_config.NumberColumn(

                    "Feature Jaccard overlap",

                    format="%.6f"

                )

        }

    )

    st.caption(

        "Jaccard overlap ranges from 0 to 1. Higher values "

        "indicate more of the same features were selected. "

        "This measure does not establish agreement in "

        "feature signs or contribution weights."

    )

    show_download(

        overlap_table,

        f"lime_{customer_id}_{model_name}_stability.csv",

        "lime_stability_download"

    )

    # ========================================================
    # 13. Verify explanation output structure
    # ========================================================

    seed_check = (

        fidelity["Seed"].tolist() == seeds

    )

    overlap_check = bool(

        len(overlap_table) == 3

        and overlap_table[

            "Feature_Jaccard_overlap"

        ].between(0, 1).all()

    )

    fidelity_check = bool(

        np.isfinite(

            fidelity[

                [

                    "Local_R2",

                    "Model_probability",

                    "Surrogate_probability",

                    "Absolute_probability_gap"

                ]

            ].to_numpy(dtype=float)

        ).all()

    )

    verification_table = pd.DataFrame([

        {

            "Verification_test": "Random seed coverage",

            "Observed_result": (

                str(fidelity["Seed"].tolist())

            ),

            "Outcome": (

                "PASS"

                if seed_check

                else "FAIL"

            )

        },

        {

            "Verification_test": "Pairwise feature overlap",

            "Observed_result": (

                f"{len(overlap_table)} seed comparisons"

            ),

            "Outcome": (

                "PASS"

                if overlap_check

                else "FAIL"

            )

        },

        {

            "Verification_test": "Finite fidelity results",

            "Observed_result": (

                f"{len(fidelity)} fidelity records"

            ),

            "Outcome": (

                "PASS"

                if fidelity_check

                else "FAIL"

            )

        }

    ])

    st.subheader("LIME output verification")

    st.dataframe(

        verification_table,

        hide_index=True

    )

    show_download(

        verification_table,

        f"lime_{customer_id}_{model_name}_verification.csv",

        "lime_verification_download"

    )

    show_download(

        saved["settings"],

        f"lime_{customer_id}_{model_name}_settings.csv",

        "lime_settings_download"

    )

    if verification_table["Outcome"].eq("PASS").all():

        st.success(

            "LIME output structure checks passed."

        )

    else:

        st.error(

            "One or more LIME output checks failed."

        )

    st.warning(

        "Successful output checks do not establish high "

        "explanation fidelity or stability. Low local R² "

        "or a large probability gap weakens the local "

        "explanation. The surrogate estimate is not "

        "necessarily bounded between zero and one. "

        "Synthetic neighbourhoods may also contain "

        "unrealistic financial combinations. "

        "The explanation is not causal."

    )