import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

D = Path(__file__).parent / "data"
st.set_page_config(page_title="ClickPath", layout="wide")
st.title("ClickPath: product analytics, A/B test and propensity model")
st.caption("Simulated e-commerce data (40,000 signups, seeded generator in analysis/). Built to show the method, not real company results.")

funnel = pd.read_csv(D / "funnel.csv"); seg = pd.read_csv(D / "segments.csv")
coh = pd.read_csv(D / "cohorts.csv"); abs_ = pd.read_csv(D / "ab_segments.csv")
ab = json.load(open(D / "ab_result.json")); mdl = json.load(open(D / "model.json"))
imp = pd.read_csv(D / "feature_importance.csv"); dec = pd.read_csv(D / "decile_lift.csv")

t1, t2, t3, t4 = st.tabs(["Funnel", "Retention", "A/B test", "Propensity model"])

with t1:
    c1, c2 = st.columns([3, 2])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(funnel.step[::-1], funnel.users[::-1], color="#2a6f97")
    for i, (u, p) in enumerate(zip(funnel.users[::-1], funnel.pct_of_signups[::-1])):
        ax.text(u, i, f" {p}%", va="center")
    ax.spines[["top", "right"]].set_visible(False); c1.pyplot(fig)
    c2.dataframe(funnel, hide_index=True)
    dim = st.selectbox("Break conversion down by", ["channel", "device", "country"])
    s = seg[seg.dimension == dim].sort_values("conversion")
    fig, ax = plt.subplots(figsize=(6, 2.6)); ax.barh(s.segment, 100 * s.conversion, color="#468faf")
    ax.set_xlabel("Purchase conversion %"); ax.spines[["top", "right"]].set_visible(False); st.pyplot(fig)

with t2:
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(coh.cohort_week, 100 * coh.d7, marker="o", label="Day 7"); ax.plot(coh.cohort_week, 100 * coh.d14, marker="o", label="Day 14")
    ax.set_ylabel("% of cohort returning"); ax.legend(); ax.spines[["top", "right"]].set_visible(False); st.pyplot(fig)
    st.dataframe(coh, hide_index=True)

with t3:
    sig = ab["p_value"] < 0.05
    st.subheader("Checkout redesign: " + ("significant" if sig else "NOT statistically significant"))
    a, b, c, d = st.columns(4)
    a.metric("Control conversion", f'{100*ab["control_conv"]:.2f}%'); b.metric("Treatment conversion", f'{100*ab["treatment_conv"]:.2f}%')
    c.metric("Absolute lift", f'{ab["abs_lift_pp"]} pp'); d.metric("p-value", ab["p_value"])
    st.write(f'95% CI for lift: **{ab["ci95_low_pp"]} to {ab["ci95_high_pp"]} pp**. Sample-ratio check p = {ab["srm_p_value"]} (split is clean). '
             f'Revenue per user: ${ab["rpu_control"]} vs ${ab["rpu_treatment"]} (p = {ab["rpu_p_value"]}).')
    st.info(f'**Decision:** do not ship on this evidence alone. The interval includes zero. Detecting a lift this size at 80% power needs about '
            f'{ab["n_needed_per_arm_for_observed_lift"]:,} users per arm; we have about {ab["control_users"]:,}. Recommendation: extend the test.')
    fig, ax = plt.subplots(figsize=(6, 3)); s = abs_.sort_values("lift_pp")
    ax.barh(s.segment, s.lift_pp, color="#2a6f97"); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Lift (pp)")
    ax.spines[["top", "right"]].set_visible(False); st.pyplot(fig)
    st.caption("Segment lifts are descriptive only: splitting a flat test into 8 segments invites false positives.")

with t4:
    a, b, c = st.columns(3)
    a.metric("AUC, logistic regression", mdl["auc_logreg"]); b.metric("AUC, gradient boosting", mdl["auc_gradient_boosting"]); c.metric("Top-decile lift", f'{mdl["top_decile_lift"]}x')
    st.write("Predicts purchase from channel, device, country and early browsing behaviour. The boosted model barely beats the simple one, so a logistic regression is the sensible one to ship.")
    fig, ax = plt.subplots(figsize=(6, 3)); ax.barh(imp.feature[::-1], imp.importance[::-1], color="#468faf")
    ax.spines[["top", "right"]].set_visible(False); st.pyplot(fig)
    st.caption("High AUC is partly because add-to-cart is a strong funnel signal that comes right before purchase; in production you would score earlier in the session.")
