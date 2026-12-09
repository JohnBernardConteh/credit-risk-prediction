
from pathlib import Path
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
        "Notebook artefact verification and Streamlit "
        "interface verification are separate procedures. "
        "Successful artefact export does not establish "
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
    # 6. Research documentation
    # ========================================================

    st.subheader("Research documentation")

    st.write(
        "The following documents provide further details "
        "about the research background, methodology, "
        "experimental findings, contributions and limitations."
    )

    st.markdown(
        """
        **Research title:**  
        Explainable and Bias-Aware Machine Learning for
        Credit Risk Prediction: A Framework for Fair and
        Inclusive Financial Decision-Making

        **Researcher:** John Bernard Conteh  
        **Programme:** MSc Artificial Intelligence  
        **Institution:** University of Wolverhampton  
        **Supervisor:** Jordan Brennan  
        **Year:** 2026
        """
    )

    documents_dir = (
        Path(__file__).resolve().parent / "Documents"
    )

    summary_path = (
        documents_dir / "Research_Summary.pdf"
    )

    dissertation_path = (
        documents_dir /
        "John_Bernard_Conteh_MSc_Dissertation.pdf"
    )

    summary_col, dissertation_col = st.columns(2)

    with summary_col:

        st.markdown("**Research summary**")

        st.write(
            "A concise overview of the research methodology, "
            "key findings, contributions and limitations."
        )

        if summary_path.is_file():

            st.download_button(
                label="Download Research Summary (PDF)",
                data=summary_path.read_bytes(),
                file_name="Research_Summary.pdf",
                mime="application/pdf",
                key="download_research_summary"
            )

        else:

            st.warning(
                "The research summary is currently unavailable."
            )

    with dissertation_col:

        st.markdown("**Full MSc dissertation**")

        st.write(
            "The complete research report, including the "
            "literature review, methodology, experimental "
            "evaluation, discussion and conclusions."
        )

        if dissertation_path.is_file():

            st.download_button(
                label="Download MSc Dissertation (PDF)",
                data=dissertation_path.read_bytes(),
                file_name="John_Bernard_Conteh_MSc_Dissertation.pdf",
                mime="application/pdf",
                key="download_msc_dissertation"
            )

        else:

            st.warning(
                "The MSc dissertation is currently unavailable."
            )

    st.markdown(
        "[View research repository on GitHub]"
        "(https://github.com/JohnBernardConteh/credit-risk-prediction)"
    )

    st.markdown(
        "[View research notebook on GitHub]"
        "(https://github.com/JohnBernardConteh/credit-risk-prediction/blob/main/John_Bernard_Conteh_Project.ipynb)"
    )

    # ========================================================
    # 7. Research limitations
    # ========================================================

    st.subheader("Research limitations")

    st.warning(
        "Research demonstration only. Predictions are not "
        "lending approvals or rejection decisions. "
        "Financial inclusion motivates the study but is "
        "not directly measured. The prototype has not been "
        "established as suitable for operational lending."
    )


