import streamlit as st

from shared import (
    get_bundle,
    load_table
)


def render():

    st.title(
        "Explainable and Bias-Aware Credit Risk"
    )

    st.write(

        "A research prototype for comparing credit-default "

        "predictions, model explanations, demographic "

        "disparities and prediction reliability."

    )

    # ========================================================
    # 1. Research aim
    # ========================================================

    st.subheader("Research aim")

    st.write(

        "Investigate credit-default prediction using "

        "machine learning, with attention to predictive "

        "performance, demographic fairness, probability "

        "quality and explanation reliability."

    )

    # ========================================================
    # 2. Models demonstrated
    # ========================================================

    st.subheader("Models demonstrated")

    bundle = get_bundle()

    st.write(

        "The application compares an unweighted XGBoost "

        "model with a sex-reweighed XGBoost model. "

        "Both configurations were fitted during the "

        "notebook experiments."

    )

    model_col, threshold_col = st.columns(2)

    model_col.metric(

        "Fitted model configurations",

        len(bundle["models"])

    )

    threshold_col.metric(

        "Fixed research threshold",

        f"{bundle['threshold']:.2f}"

    )

    # ========================================================
    # 3. Dataset and prototype coverage
    # ========================================================

    st.subheader("Dataset and prototype coverage")

    st.write(

        "The UCI dataset contains 30,000 credit card "

        "customers in Taiwan. The target records default "

        "in the following month."

    )

    demo = load_table(
        "demo_customers.csv"
    )

    sources = load_table(
        "customer_sources.csv"
    )

    if not demo["ID"].is_unique:

        raise ValueError(
            "Duplicate demonstration customer IDs found."
        )

    if not sources["ID"].is_unique:

        raise ValueError(
            "Duplicate customer source records found."
        )

    if set(demo["ID"]) != set(sources["ID"]):

        raise ValueError(
            "Customer records and dataset sources do not match."
        )

    test_count = int(

        sources["DATA_SOURCE"].eq(
            "Held-out test"
        ).sum()

    )

    development_cases = int(

        sources["DATA_SOURCE"].eq(
            "Development case study"
        ).sum()

    )

    if test_count + development_cases != len(demo):

        raise ValueError(
            "An unexpected dataset source was found."
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "Original dataset",

        "30,000"

    )

    col2.metric(

        "Development dataset",

        "24,000"

    )

    col3.metric(

        "Held-out test customers",

        f"{test_count:,}"

    )

    col4.metric(

        "Prototype customers",

        f"{len(demo):,}"

    )

    st.info(

        f"The prototype provides access to {len(demo):,} "

        f"customers, comprising {test_count:,} held-out "

        f"test customers and {development_cases} selected "

        "development-set case studies."

    )

    st.write(

        "The development-set case studies are included "

        "for individual prediction, explanation and "

        "restricted scenario demonstration purposes only."

    )

    st.write(

        "Final predictive performance, probability "

        "calibration, demographic fairness and uncertainty "

        "results remain restricted to the original "

        "held-out test dataset."

    )

    # ========================================================
    # 4. Technical verification scope
    # ========================================================

    st.subheader("Technical verification")

    st.write(

        "The fitted models, customer records, calibration "

        "tables, LIME reference data and input validation "

        "policy were exported from the research notebook."

    )

    st.caption(

        "Notebook artifact verification and Streamlit "

        "interface verification are separate procedures. "

        "Successful artifact export does not establish "

        "practical usefulness to financial decision-makers."

    )

    # ========================================================
    # 5. Application navigation
    # ========================================================

    st.subheader("How to use the prototype")

    st.markdown(
        """
        1. Open **Customer prediction** to inspect an individual customer.
        2. Compare the probabilities produced by both models.
        3. View individual SHAP explanations.
        4. Open **Model evaluation** to inspect the saved test results.
        5. Review **Fairness and uncertainty**.
        6. Enter a new profile using **Manual prediction**.
        7. Upload customer records through **CSV predictions**.
        8. Compare predicted probabilities and observed rates through **Calibration**.
        9. Generate local explanations through **LIME explanation**.
        10. Explore restricted payment changes through **Scenario exploration**.
        """
    )

    # ========================================================
    # 6. Research limitations
    # ========================================================

    st.warning(

        "Research demonstration only. Predictions are not "

        "lending approvals or rejection decisions. "

        "Financial inclusion motivates the study but is "

        "not directly measured. The prototype has not been "

        "established as suitable for operational lending."

    )