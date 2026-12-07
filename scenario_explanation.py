import numpy as np
import pandas as pd
import streamlit as st

from shared import (
    get_bundle,
    get_customer_source,
    load_input_policy,
    predict_default,
    select_demo_customer,
    show_download,
)


def render():

    st.title("Restricted payment scenario")

    # ========================================================
    # 1. Select a demonstration customer
    # ========================================================

    customer_id, customer = select_demo_customer(

        "scenario_customer"

    )

    source = get_customer_source(
        customer_id
    )

    bundle = get_bundle()

    models = bundle["models"]

    features = bundle["features"]

    threshold = float(
        bundle["threshold"]
    )

    policy = load_input_policy()

    feature = policy["scenario_feature"]

    upper_bound = int(

        policy["scenario_upper_bound"]

    )

    original_payment = float(

        customer.iloc[0][feature]

    )

    grid_size = 201

    # ========================================================
    # 2. Display restricted search configuration
    # ========================================================

    st.subheader("Scenario search configuration")

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "Recorded payment",

        f"NT${original_payment:,.0f}"

    )

    col2.metric(

        "Search upper boundary",

        f"NT${upper_bound:,}"

    )

    col3.metric(

        "Decision threshold",

        f"{threshold:.2f}"

    )

    st.write(

        f"Permitted feature: **{feature}**"

    )

    st.caption(

        f"The restricted search uses up to {grid_size} "

        "grid points. All other predictors are held fixed."

    )

    st.warning(

        "This changes a recorded past payment hypothetically. "

        "It does not establish affordability, a feasible action "

        "or a reduction in actual default risk."

    )

    # ========================================================
    # 3. Generate permitted payment candidates
    # ========================================================

    result_key = (

        customer_id,

        feature,

        upper_bound,

        threshold

    )

    if st.button(

        "Run restricted search",

        key="run_restricted_search"

    ):

        st.session_state.pop(

            "scenario_generated_results",

            None

        )

        if original_payment < upper_bound:

            candidate_payments = np.unique(

                np.ceil(

                    np.linspace(

                        original_payment,

                        upper_bound,

                        grid_size

                    )

                ).astype(int)

            )

            candidate_payments = candidate_payments[

                (

                    candidate_payments

                    > original_payment

                )

                & (

                    candidate_payments

                    <= upper_bound

                )

            ]

        else:

            candidate_payments = np.array(

                [],

                dtype=int

            )

        # Confirm that the candidate grid respects the policy.

        if len(candidate_payments) > 0:

            if not (

                (candidate_payments > original_payment).all()

                and (candidate_payments <= upper_bound).all()

            ):

                raise ValueError(

                    "Restricted candidate payment validation failed."

                )

        # ====================================================
        # 4. Evaluate the restricted search for both models
        # ====================================================

        results = []

        for model_name, model in models.items():

            original_probability = predict_default(

                model,

                customer

            )

            result = {

                "Customer_ID": customer_id,

                "Data_source": source,

                "Model": model_name,

                "Changed_feature": feature,

                "Original_payment": original_payment,

                "Search_upper_bound": upper_bound,

                "Original_probability": original_probability,

                "Decision_threshold": threshold,

                "Available_candidates": len(

                    candidate_payments

                ),

                "Candidates_evaluated": 0,

                "Scenario_payment": np.nan,

                "Payment_increase": np.nan,

                "Scenario_probability": np.nan,

                "Probability_reduction": np.nan,

                "Batch_scenario_probability": np.nan,

                "Scenario_probability_difference": np.nan,

                "Other_predictors_unchanged": "N/A",

                "Payment_increase_valid": "N/A",

                "Within_search_boundary": "N/A",

                "Threshold_crossed": "N/A",

                "First_successful_grid_value": "N/A",

                "Scenario_verification": "N/A"

            }

            # ================================================
            # 4.1 Already below the decision threshold
            # ================================================

            if original_probability < threshold:

                result["Status"] = (

                    "Already below threshold"

                )

            # ================================================
            # 4.2 No permitted payment increases
            # ================================================

            elif len(candidate_payments) == 0:

                result["Status"] = (

                    "No permitted increases in search range"

                )

            # ================================================
            # 4.3 Evaluate all permitted grid values
            # ================================================

            else:

                candidates = pd.concat(

                    [customer] * len(candidate_payments),

                    ignore_index=True

                )

                candidates[feature] = (

                    candidate_payments

                )

                default_position = list(

                    model.classes_

                ).index(1)

                probabilities = model.predict_proba(

                    candidates

                )[:, default_position].astype(float)

                if not np.isfinite(

                    probabilities

                ).all():

                    raise ValueError(

                        f"Non-finite scenario probabilities "

                        f"from {model_name}."

                    )

                if (

                    (probabilities < 0).any()

                    or (probabilities > 1).any()

                ):

                    raise ValueError(

                        f"Invalid scenario probabilities "

                        f"from {model_name}."

                    )

                result["Candidates_evaluated"] = (

                    len(candidate_payments)

                )

                successful = np.flatnonzero(

                    probabilities < threshold

                )

                # ============================================
                # 4.4 No decision change on the grid
                # ============================================

                if len(successful) == 0:

                    result["Status"] = (

                        "No decision change found on this grid"

                    )

                # ============================================
                # 4.5 Verify a successful restricted scenario
                # ============================================

                else:

                    position = int(

                        successful[0]

                    )

                    scenario = candidates.iloc[

                        [position]

                    ].copy()

                    unchanged = [

                        column

                        for column in features

                        if column != feature

                    ]

                    # Verify that no other predictor changed.

                    other_predictors_unchanged = (

                        np.array_equal(

                            scenario[unchanged].to_numpy(),

                            customer[unchanged].to_numpy()

                        )

                    )

                    # Recalculate the selected scenario separately.

                    verified_probability = predict_default(

                        model,

                        scenario

                    )

                    batch_probability = float(

                        probabilities[position]

                    )

                    probability_difference = abs(

                        verified_probability

                        - batch_probability

                    )

                    new_payment = float(

                        scenario.iloc[0][feature]

                    )

                    payment_increase = (

                        new_payment

                        - original_payment

                    )

                    payment_increase_valid = (

                        payment_increase > 0

                    )

                    within_boundary = (

                        new_payment <= upper_bound

                    )

                    threshold_crossed = (

                        original_probability >= threshold

                        and verified_probability < threshold

                    )

                    # Confirm no earlier grid value succeeded.

                    first_successful = bool(

                        (

                            probabilities[:position]

                            >= threshold

                        ).all()

                    )

                    probability_agreement = (

                        probability_difference <= 1e-6

                    )

                    scenario_pass = (

                        other_predictors_unchanged

                        and payment_increase_valid

                        and within_boundary

                        and threshold_crossed

                        and first_successful

                        and probability_agreement

                    )

                    result.update({

                        "Status": (

                            "Decision change found"

                            if scenario_pass

                            else "Scenario verification failed"

                        ),

                        "Scenario_payment": new_payment,

                        "Payment_increase": payment_increase,

                        "Scenario_probability": (

                            verified_probability

                        ),

                        "Probability_reduction": (

                            original_probability

                            - verified_probability

                        ),

                        "Batch_scenario_probability": (

                            batch_probability

                        ),

                        "Scenario_probability_difference": (

                            probability_difference

                        ),

                        "Other_predictors_unchanged": (

                            "PASS"

                            if other_predictors_unchanged

                            else "FAIL"

                        ),

                        "Payment_increase_valid": (

                            "PASS"

                            if payment_increase_valid

                            else "FAIL"

                        ),

                        "Within_search_boundary": (

                            "PASS"

                            if within_boundary

                            else "FAIL"

                        ),

                        "Threshold_crossed": (

                            "PASS"

                            if threshold_crossed

                            else "FAIL"

                        ),

                        "First_successful_grid_value": (

                            "PASS"

                            if first_successful

                            else "FAIL"

                        ),

                        "Scenario_verification": (

                            "PASS"

                            if scenario_pass

                            else "FAIL"

                        )

                    })

            results.append(
                result
            )

        # ====================================================
        # 5. Preserve generated results
        # ====================================================

        results_table = pd.DataFrame(
            results
        )

        st.session_state[
            "scenario_generated_results"
        ] = {

            "key": result_key,

            "results": results_table,

            "candidate_count": len(candidate_payments)

        }

    # ========================================================
    # 6. Retrieve the stored scenario results
    # ========================================================

    saved = st.session_state.get(

        "scenario_generated_results"

    )

    if saved is None or saved["key"] != result_key:

        st.caption(

            "Click Run restricted search to generate "

            "scenario results for the selected customer."

        )

        return

    results_table = saved["results"]

    st.subheader("Restricted scenario results")

    st.caption(

        f"Permitted candidate payments: "

        f"{saved['candidate_count']:,}"

    )

    # ========================================================
    # 7. Display model-specific scenario results
    # ========================================================

    columns = st.columns(
        len(models)
    )

    for column, (_, row) in zip(

        columns,

        results_table.iterrows()

    ):

        with column:

            st.markdown(

                f"**{row['Model'].replace('_', ' ')}**"

            )

            st.metric(

                "Original default probability",

                f"{row['Original_probability']:.2%}"

            )

            if row["Scenario_verification"] == "PASS":

                st.metric(

                    "Scenario default probability",

                    f"{row['Scenario_probability']:.2%}"

                )

                st.write(

                    f"Scenario payment: "

                    f"NT${row['Scenario_payment']:,.0f}"

                )

                st.write(

                    f"Payment increase: "

                    f"NT${row['Payment_increase']:,.0f}"

                )

                st.success(

                    "Restricted scenario verification passed."

                )

            elif row["Scenario_verification"] == "FAIL":

                st.error(

                    "A candidate scenario failed verification."

                )

            else:

                st.info(
                    row["Status"]
                )

    # ========================================================
    # 8. Display precise numerical scenario results
    # ========================================================

    numerical_columns = [

        "Customer_ID",

        "Model",

        "Status",

        "Original_payment",

        "Scenario_payment",

        "Payment_increase",

        "Original_probability",

        "Scenario_probability",

        "Probability_reduction",

        "Decision_threshold",

        "Available_candidates",

        "Candidates_evaluated"

    ]

    st.dataframe(

        results_table[numerical_columns],

        hide_index=True,

        column_config={

            "Original_probability":

                st.column_config.NumberColumn(

                    "Original probability",

                    format="%.10f"

                ),

            "Scenario_probability":

                st.column_config.NumberColumn(

                    "Scenario probability",

                    format="%.10f"

                ),

            "Probability_reduction":

                st.column_config.NumberColumn(

                    "Probability reduction",

                    format="%.10f"

                ),

        }

    )

    # ========================================================
    # 9. Display scenario verification evidence
    # ========================================================

    st.subheader("Restricted scenario verification")

    verification_columns = [

        "Customer_ID",

        "Model",

        "Changed_feature",

        "Other_predictors_unchanged",

        "Payment_increase_valid",

        "Within_search_boundary",

        "Threshold_crossed",

        "First_successful_grid_value",

        "Scenario_probability_difference",

        "Scenario_verification"

    ]

    verification_table = results_table[

        verification_columns

    ].copy()

    st.dataframe(

        verification_table,

        hide_index=True,

        column_config={

            "Scenario_probability_difference":

                st.column_config.NumberColumn(

                    "Batch versus single prediction difference",

                    format="%.10e"

                )

        }

    )

    show_download(

        results_table,

        f"restricted_scenarios_{customer_id}.csv",

        "scenario_download"

    )

    show_download(

        verification_table,

        f"scenario_verification_{customer_id}.csv",

        "scenario_verification_download"

    )

    st.caption(

        "PASS indicates that a successful scenario changed "

        "only the permitted payment feature, increased the "

        "payment within the search boundary, crossed below "

        "the threshold and passed numerical verification."

    )

    st.caption(

        "N/A indicates that no successful decision-changing "

        "scenario was available or required. It is not "

        "automatically a verification failure."

    )

    st.warning(

        "A successful result is the smallest successful "

        "payment among the grid values examined. It is "

        "not necessarily a globally minimal counterfactual. "

        "Failure to find a decision change means no change "

        "was found within this restricted search."

    )