import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

D = Path(__file__).parent / "data"
st.set_page_config(page_title="ClickPath", page_icon="🧭", layout="wide")

BG, PANEL, TXT, MUTED = "#0B1020", "#141B2D", "#E6EAF2", "#8B95AD"
TEAL, AMBER, ROSE, BLUE, VIOLET = "#2DD4BF", "#F59E0B", "#FB7185", "#60A5FA", "#A78BFA"
plt.rcParams.update({"figure.facecolor": PANEL, "axes.facecolor": PANEL, "savefig.facecolor": PANEL,
    "text.color": TXT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TXT,
    "axes.edgecolor": PANEL, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False})

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1200px;}}
.hero h1 {{font-size: 2.6rem; margin: 0; letter-spacing: -0.02em;}}
.hero p {{color: {MUTED}; font-size: 1.05rem; margin-top: .3rem;}}
.pill {{display:inline-block; padding:2px 10px; border-radius:99px; background:#1E2A44; color:{TEAL}; font-size:.78rem; margin-right:6px;}}
.card {{background:{PANEL}; border:1px solid #1F2A44; border-radius:14px; padding:16px 18px; height:100%;}}
.card .k {{color:{MUTED}; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em;}}
.card .v {{font-size:2rem; font-weight:700; margin:2px 0;}}
.card .s {{color:{MUTED}; font-size:.85rem;}}
.insight {{border-left:3px solid {TEAL}; padding:.6rem 1rem; background:#10192C; border-radius:0 10px 10px 0; margin:.4rem 0 1rem 0;}}
.warn {{border-left-color:{AMBER};}}
</style>""", unsafe_allow_html=True)

funnel = pd.read_csv(D / "funnel.csv"); seg = pd.read_csv(D / "segments.csv")
coh = pd.read_csv(D / "cohorts.csv"); abs_ = pd.read_csv(D / "ab_segments.csv")
ab = json.load(open(D / "ab_result.json")); mdl = json.load(open(D / "model.json"))
imp = pd.read_csv(D / "feature_importance.csv"); dec = pd.read_csv(D / "decile_lift.csv")

def card(k, v, s, color=TXT):
    return f'<div class="card"><div class="k">{k}</div><div class="v" style="color:{color}">{v}</div><div class="s">{s}</div></div>'

st.markdown('<div class="hero"><span class="pill">Product analytics</span><span class="pill">A/B testing</span><span class="pill">ML</span>'
            '<h1>ClickPath</h1><p>Where shoppers drop out, whether the new checkout actually worked, and who is likely to buy. '
            'Simulated data (40,000 signups) built to demonstrate the method.</p></div>', unsafe_allow_html=True)
st.write("")
c = st.columns(4)
c[0].markdown(card("Signups", f'{int(funnel.users.iloc[0]):,}', "analysed"), unsafe_allow_html=True)
c[1].markdown(card("Purchase rate", f'{funnel.pct_of_signups.iloc[-1]}%', "signup to purchase", TEAL), unsafe_allow_html=True)
c[2].markdown(card("Biggest leak", "View to cart", f'only {funnel.step_conversion_pct.iloc[2]}% continue', ROSE), unsafe_allow_html=True)
c[3].markdown(card("A/B verdict", "Not proven", f'p = {ab["p_value"]}, extend the test', AMBER), unsafe_allow_html=True)
st.write("")

t1, t2, t3, t4 = st.tabs(["Funnel", "Retention", "A/B test", "Propensity model"])

with t1:
    st.markdown(f'<div class="insight"><b>Finding:</b> 6 in 10 signups look at a product, but only 1 in 3 of those add to cart. '
                f'That step loses the most people, so it is the best place to experiment.</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    n = len(funnel); cols = [BLUE, "#4F9BEA", TEAL, "#34D399", "#86EFAC"]
    for i, r in funnel.iterrows():
        w = r.users / funnel.users.iloc[0]
        ax.barh(n - 1 - i, w, left=(1 - w) / 2, height=.56, color=cols[i], zorder=2)
        lab = f'{int(r.users):,}  ({r.pct_of_signups}%)'
        ax.text(0, n - 1 - i + .33, r.step.replace("_", " ").title(), color=MUTED, fontsize=10, va="bottom")
        if w > .5:
            ax.text(.5, n - 1 - i, lab, ha="center", va="center", color="#06121F", fontweight="bold", fontsize=11, zorder=3)
        else:
            ax.text((1 + w) / 2 + .015, n - 1 - i, lab, ha="left", va="center", color=TXT, fontweight="bold", fontsize=11, zorder=3)
        if i > 0:
            ax.text(1.1, n - 1 - i + .5, f'-{100 - r.step_conversion_pct:.0f}% lost', color=ROSE, va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1.25); ax.set_ylim(-.5, n + .1); ax.set_yticks([]); ax.set_xticks([]); st.pyplot(fig, width="stretch")
    st.caption("Red figures show the share of people lost at each step.")

    dim = st.radio("Compare purchase rate by", ["channel", "device", "country"], horizontal=True)
    s = seg[seg.dimension == dim].sort_values("conversion"); avg = funnel.pct_of_signups.iloc[-1]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    y = np.arange(len(s)); ax.hlines(y, avg, 100 * s.conversion, color="#2A3656", lw=3, zorder=1)
    ax.scatter(100 * s.conversion, y, s=140, color=np.where(100 * s.conversion >= avg, TEAL, ROSE), zorder=3)
    for yi, v in zip(y, 100 * s.conversion): ax.text(v, yi + .28, f'{v:.1f}%', ha="center", fontsize=10)
    ax.axvline(avg, color=MUTED, ls="--", lw=1); ax.text(avg, len(s) - .35, f' average {avg}%', color=MUTED, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(s.segment); ax.set_xlabel("purchase rate, %"); st.pyplot(fig, width="stretch")

with t2:
    st.markdown('<div class="insight"><b>Finding:</b> retention is steady across weekly cohorts, so growth in signups is not coming at the cost of quality.</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 3.6)); x = range(len(coh))
    ax.fill_between(x, 100 * coh.d7, color=BLUE, alpha=.18); ax.plot(x, 100 * coh.d7, color=BLUE, lw=3, marker="o", label="Returned by day 7")
    ax.fill_between(x, 100 * coh.d14, color=VIOLET, alpha=.18); ax.plot(x, 100 * coh.d14, color=VIOLET, lw=3, marker="o", label="Returned by day 14")
    ax.set_xticks(list(x)); ax.set_xticklabels([w[5:] for w in coh.cohort_week]); ax.set_ylim(0, None); ax.set_ylabel("% of cohort")
    ax.grid(axis="y", color="#1F2A44"); ax.legend(frameon=False, loc="upper right"); ax.set_xlabel("signup week (start date)"); st.pyplot(fig, width="stretch")

with t3:
    sig = ab["p_value"] < .05
    st.markdown(f'<div class="insight warn"><b>Decision:</b> do not ship on this evidence. The redesign lifted conversion by {ab["abs_lift_pp"]} points '
                f'({ab["rel_lift_pct"]}% relative), but the 95% interval ({ab["ci95_low_pp"]} to {ab["ci95_high_pp"]} pp) includes zero. '
                f'Extend the test to about {ab["n_needed_per_arm_for_observed_lift"]:,} users per arm.</div>', unsafe_allow_html=True)
    a, b, cc = st.columns(3)
    a.markdown(card("Control", f'{100*ab["control_conv"]:.2f}%', f'{ab["control_users"]:,} users'), unsafe_allow_html=True)
    b.markdown(card("Treatment", f'{100*ab["treatment_conv"]:.2f}%', f'{ab["treatment_users"]:,} users', TEAL), unsafe_allow_html=True)
    cc.markdown(card("Randomisation check", "Passed", f'sample-ratio p = {ab["srm_p_value"]}'), unsafe_allow_html=True)
    st.write("")
    l, r = st.columns(2)
    with l:
        fig, ax = plt.subplots(figsize=(5.4, 3))
        lo, hi, m = ab["ci95_low_pp"], ab["ci95_high_pp"], ab["abs_lift_pp"]
        ax.axvspan(-1, 0, color=ROSE, alpha=.08); ax.axvline(0, color=MUTED, lw=1.2)
        ax.hlines(0, lo, hi, color=AMBER, lw=8, capstyle="round"); ax.scatter([m], [0], s=170, color="white", zorder=3)
        ax.text(m, .22, f'{m:+.2f} pp', ha="center", fontweight="bold"); ax.text(lo, -.3, f'{lo}', ha="center", color=MUTED, fontsize=9); ax.text(hi, -.3, f'{hi}', ha="center", color=MUTED, fontsize=9)
        ax.set_ylim(-.6, .6); ax.set_xlim(-1, 1.5); ax.set_yticks([]); ax.set_xlabel("lift in conversion, percentage points"); ax.set_title("Lift with 95% interval", color=TXT, loc="left")
        st.pyplot(fig, width="stretch")
    with r:
        fig, ax = plt.subplots(figsize=(5.4, 3)); need = ab["n_needed_per_arm_for_observed_lift"]; have = ab["control_users"]
        ax.barh([0], [need], color="#1F2A44", height=.5); ax.barh([0], [have], color=AMBER, height=.5)
        ax.text(have / 2, 0, f'have {have:,}', ha="center", va="center", color="#1A1100", fontweight="bold")
        ax.text(need, .45, f'need {need:,}', ha="right", color=MUTED, fontsize=10)
        ax.set_yticks([]); ax.set_ylim(-.6, .8); ax.set_xlabel("users per arm"); ax.set_title("Sample size for 80% power", color=TXT, loc="left")
        st.pyplot(fig, width="stretch")
    st.markdown("**Does the lift differ by segment?**")
    s = abs_.sort_values("lift_pp"); fig, ax = plt.subplots(figsize=(10, 3))
    ax.barh(s.segment + "  (" + s.dimension + ")", s.lift_pp, color=np.where(s.lift_pp > 0, TEAL, ROSE), height=.55)
    ax.axvline(0, color=MUTED, lw=1); ax.set_xlabel("lift, percentage points"); st.pyplot(fig, width="stretch")
    st.caption("Descriptive only. Slicing one flat test into 8 segments creates false positives, so none of these would justify a decision.")

with t4:
    st.markdown(f'<div class="insight"><b>Finding:</b> a plain logistic regression (AUC {mdl["auc_logreg"]}) matches gradient boosting ({mdl["auc_gradient_boosting"]}). '
                f'Ship the simple, explainable model. The top 10% of scored users buy at {mdl["top_decile_lift"]}x the average rate.</div>', unsafe_allow_html=True)
    l, r = st.columns(2)
    with l:
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        ax.bar(dec.decile, dec.lift_vs_avg, color=[TEAL if d == 10 else "#2A3656" for d in dec.decile]); ax.axhline(1, color=MUTED, ls="--", lw=1)
        ax.set_xticks(dec.decile); ax.set_xlabel("score decile (10 = highest)"); ax.set_ylabel("lift vs average"); ax.set_title("Lift by decile", color=TXT, loc="left")
        st.pyplot(fig, width="stretch")
    with r:
        i2 = imp.sort_values("importance"); fig, ax = plt.subplots(figsize=(5.4, 3.4))
        ax.hlines(range(len(i2)), 0, i2.importance, color="#2A3656", lw=3); ax.scatter(i2.importance, range(len(i2)), s=90, color=VIOLET, zorder=3)
        ax.set_yticks(range(len(i2))); ax.set_yticklabels(i2.feature); ax.set_title("What drives the score", color=TXT, loc="left")
        st.pyplot(fig, width="stretch")
    st.caption("AUC is optimistic: add-to-cart sits right before purchase. In production you would score earlier in the session.")

st.markdown(f"<p style='color:{MUTED};font-size:.85rem;margin-top:2rem'>Code and method: github.com/minall03/clickpath</p>", unsafe_allow_html=True)
