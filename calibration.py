import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from shared import get_bundle, load_table, show_download


def render():
    st.title("Probability calibration")

    st.write(
        "Compare average predicted default probabilities with "
        "observed default rates in the saved test-set risk groups."
    )

    models = get_bundle()["models"]
    calibration_tables = {
        model_name: load_table(f"calibration_{model_name}.csv")
        for model_name in models
    }

    fig, ax = plt.subplots(figsize=(7, 5))

    try:
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="black",
            label="Perfect calibration"
        )

        for model_name, table in calibration_tables.items():
            observed = table["Observed_default_rate"]
            lower_error = (
                observed - table["Observed_rate_CI_low"]
            ).clip(lower=0)
            upper_error = (
                table["Observed_rate_CI_high"] - observed
            ).clip(lower=0)

            ax.errorbar(
                table["Mean_predicted_risk"],
                observed,
                yerr=np.vstack([lower_error, upper_error]),
                marker="o",
                capsize=3,
                label=model_name.replace("_", " ")
            )

        ax.set_xlabel("Mean predicted default probability")
        ax.set_ylabel("Observed default rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()
        st.pyplot(fig)

    finally:
        plt.close(fig)

    model_name = st.selectbox("View calibration table", list(models))
    table = calibration_tables[model_name]

    st.dataframe(table, hide_index=True)

    show_download(
        table,
        f"calibration_{model_name}.csv",
        "calibration_download"
    )

    st.caption(
        "Error bars show approximate 95% Wilson intervals for "
        "observed default rates. These are the notebook's saved "
        "test results. This page does not fit a calibration model."
    )

    st.info(
        "Agreement across risk groups does not establish "
        "reliability within every demographic group."
    )