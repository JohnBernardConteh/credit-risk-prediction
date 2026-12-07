import streamlit as st

from shared import load_table, show_download


def render():
    st.title("Model evaluation")

    st.write(
        "These results were exported from the completed notebook. "
        "The application does not retrain models or change the "
        "test-set evaluation."
    )

    performance = load_table("test_performance.csv")
    st.dataframe(performance, hide_index=True)

    st.markdown(
        """
        - **ROC-AUC:** How well the model ranks defaults above non-defaults.
        - **Average precision:** Summarises precision and recall across thresholds.
        - **Recall:** The proportion of actual defaults detected.
        - **Precision:** The proportion of flagged customers who defaulted.
        - **Brier score:** Probability error, where lower values are better.
        - **Log loss:** Probability error that penalises confident mistakes.
        """
    )

    show_download(
        performance,
        "test_performance.csv",
        "performance_download"
    )