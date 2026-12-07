import streamlit as st

from shared import get_bundle
from overview import render as show_overview
from customer_prediction import render as show_customer_prediction
from model_evaluation import render as show_model_evaluation
from fairness_and_uncertainty import render as show_fairness
from csv_prediction import render as show_csv_prediction
from manual_prediction import render as show_manual_prediction
from calibration import render as show_calibration
from lime_explanation import render as show_lime_explanation
from scenario_explanation import render as show_scenario_explanation


def main():
    st.set_page_config(
        page_title="Explainable Credit Risk",
        page_icon="📊",
        layout="wide",
    )

    # Apply the same heading colours to every page.
    st.markdown(
        """
        <style>
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3 {
            background-color: #E8EFF7;
            color: #172B4D;
            padding: 0.6rem 1rem;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    pages = {
        "Overview": show_overview,
        "Customer prediction": show_customer_prediction,
        "Model evaluation": show_model_evaluation,
        "Fairness and uncertainty": show_fairness,
        "CSV predictions": show_csv_prediction,
        "Manual prediction": show_manual_prediction,
        "Calibration": show_calibration,
        "LIME explanation": show_lime_explanation,
        "Scenario exploration": show_scenario_explanation,
    }

    st.sidebar.title("Credit Risk Prototype")
    selected_page = st.sidebar.radio("Choose a page", list(pages))

    st.sidebar.caption(
        "John Bernard Conteh | MSc Artificial Intelligence"
    )

    try:
        threshold = get_bundle()["threshold"]
        st.sidebar.info(f"Fixed research threshold: {threshold:.2f}")

        # Research resources and GitHub repository
        st.sidebar.divider()
        st.sidebar.subheader("Research Resources")

        st.sidebar.markdown(
            "[![GitHub Repository]"
            "(https://img.shields.io/badge/GitHub-Source_Code-181717?logo=github&logoColor=white)]"
            "(https://github.com/JohnBernardConteh/credit-risk-prediction)"
        )

        st.sidebar.caption(
            "Access the research notebook, source code "
            "and supporting experimental artefacts."
        )

        pages[selected_page]()

    except FileNotFoundError as error:
        st.error(str(error))
        st.info("Place your exported artifacts folder beside app.py.")


if __name__ == "__main__":
    main()