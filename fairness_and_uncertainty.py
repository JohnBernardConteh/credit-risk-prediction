import streamlit as st

from shared import load_table, show_download


def render():
    st.title("Fairness and uncertainty")

    gaps = load_table("test_fairness_gaps.csv")
    groups = load_table("test_group_metrics.csv")

    feature = st.selectbox(
        "Choose a demographic attribute",
        gaps["Feature"].unique().tolist()
    )

    selected_gaps = gaps.loc[gaps["Feature"].eq(feature)]

    st.subheader("Differences between groups")
    st.dataframe(selected_gaps, hide_index=True)

    st.caption(
        "A difference of 0.03 means a gap of 3 percentage points."
    )

    st.write(
        "Demographic parity difference compares predicted-default "
        "rates. Equalised odds difference takes the larger of the "
        "true-positive-rate gap and false-positive-rate gap."
    )

    st.subheader("Group sizes and group results")

    selected_groups = groups.loc[groups["Feature"].eq(feature)]
    st.dataframe(selected_groups, hide_index=True)

    st.warning(
        "Inspect group sizes and outcome counts before interpreting "
        "gaps. Small groups can produce unstable estimates. A blank "
        "or NaN value means a measure was undefined."
    )

    st.subheader("95% bootstrap confidence intervals")
    intervals = load_table("test_confidence_intervals.csv")
    st.dataframe(intervals, hide_index=True)

    st.subheader("Paired differences between models")
    paired = load_table("test_paired_differences.csv")
    st.dataframe(paired, hide_index=True)

    st.caption(
        "Difference = sex-reweighed minus unweighted. "
        "An interval crossing zero leaves the direction of change "
        "uncertain under this analysis. These intervals describe "
        "test-sample uncertainty for fixed fitted models."
    )

    st.info(
        "Smaller measured disparities do not establish fairness "
        "across all groups or suitability for operational lending."
    )

    show_download(
        selected_groups,
        "demographic_group_results.csv",
        "fairness_download"
    )