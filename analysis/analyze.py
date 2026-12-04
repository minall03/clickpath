"""Funnel, retention, A/B test and a purchase-propensity model. Writes small CSV/JSON for the dashboard."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

u = pd.read_csv("../data/users.csv")
out = "../dashboard/data/"
import os; os.makedirs(out, exist_ok=True)

# 1. funnel by channel and device
steps = ["viewed_product", "added_to_cart", "started_checkout", "purchased"]
funnel = pd.DataFrame({"step": ["Signed up"] + steps,
                       "users": [len(u)] + [int(u[s].sum()) for s in steps]})
funnel["pct_of_signups"] = (100 * funnel.users / len(u)).round(1)
funnel["step_conversion_pct"] = (100 * funnel.users / funnel.users.shift(1)).round(1)
funnel.to_csv(out + "funnel.csv", index=False)

seg = []
for col in ["channel", "device", "country"]:
    g = u.groupby(col).agg(users=("user_id", "count"), conversion=("purchased", "mean"),
                           revenue_per_user=("revenue", "mean"), d7=("returned_d7", "mean")).reset_index()
    g.insert(0, "dimension", col); g = g.rename(columns={col: "segment"}); seg.append(g)
pd.concat(seg).round(4).to_csv(out + "segments.csv", index=False)

# 2. weekly signup cohorts: D7 / D14 retention
u["cohort_week"] = pd.to_datetime(u.signup_date).dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")
coh = u.groupby("cohort_week").agg(users=("user_id", "count"), d7=("returned_d7", "mean"),
                                   d14=("returned_d14", "mean"), conversion=("purchased", "mean")).round(4).reset_index()
coh.to_csv(out + "cohorts.csv", index=False)

# 3. A/B test on purchase conversion
c = u[u.variant == "control"]; t = u[u.variant == "treatment"]
n1, n2 = len(c), len(t); x1, x2 = c.purchased.sum(), t.purchased.sum()
p1, p2 = x1 / n1, x2 / n2
pool = (x1 + x2) / (n1 + n2)
z = (p2 - p1) / np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
pval = 2 * (1 - stats.norm.cdf(abs(z)))
se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
ci = (p2 - p1 - 1.96 * se, p2 - p1 + 1.96 * se)
# srm check: is the split really 50/50?
srm_p = stats.chisquare([n1, n2]).pvalue
# power: sample needed per arm to detect the observed lift at 80% power
def n_per_arm(pa, pb, alpha=.05, power=.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (pa + pb) / 2
    return int(np.ceil(((za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(pa * (1 - pa) + pb * (1 - pb))) ** 2) / (pb - pa) ** 2))
rev_t = stats.ttest_ind(t.revenue, c.revenue, equal_var=False)
ab = {
    "control_users": int(n1), "treatment_users": int(n2),
    "control_conv": round(p1, 4), "treatment_conv": round(p2, 4),
    "abs_lift_pp": round(100 * (p2 - p1), 2), "rel_lift_pct": round(100 * (p2 / p1 - 1), 1),
    "z": round(float(z), 2), "p_value": round(float(pval), 4),
    "ci95_low_pp": round(100 * ci[0], 2), "ci95_high_pp": round(100 * ci[1], 2),
    "srm_p_value": round(float(srm_p), 3),
    "n_needed_per_arm_for_observed_lift": n_per_arm(p1, p2),
    "rpu_control": round(c.revenue.mean(), 2), "rpu_treatment": round(t.revenue.mean(), 2),
    "rpu_p_value": round(float(rev_t.pvalue), 4),
}
# segment heterogeneity (descriptive only; not corrected for multiple looks)
het = []
for col in ["device", "channel"]:
    for s, g in u.groupby(col):
        a = g[g.variant == "control"].purchased.mean(); b = g[g.variant == "treatment"].purchased.mean()
        het.append({"dimension": col, "segment": s, "users": len(g), "control": round(a, 4), "treatment": round(b, 4), "lift_pp": round(100 * (b - a), 2)})
pd.DataFrame(het).to_csv(out + "ab_segments.csv", index=False)
json.dump(ab, open(out + "ab_result.json", "w"), indent=2)

# 4. purchase-propensity model using only pre-purchase signals (no leakage)
feats_cat = ["channel", "device", "country"]
feats_num = ["pages_viewed", "viewed_product", "added_to_cart", "sessions_first_week"]
X = u[feats_cat + feats_num].copy()
for col in ["viewed_product", "added_to_cart"]: X[col] = X[col].astype(int)
y = u.purchased.astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=0, stratify=y)
pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), feats_cat)], remainder="passthrough")
lr = Pipeline([("p", pre), ("m", LogisticRegression(max_iter=1000))]).fit(Xtr, ytr)
gb = Pipeline([("p", pre), ("m", GradientBoostingClassifier(random_state=0))]).fit(Xtr, ytr)
auc_lr = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1]); auc_gb = roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])
base_rate = float(y.mean())
names = list(lr.named_steps["p"].get_feature_names_out())
imp = pd.DataFrame({"feature": [n.split("__")[-1] for n in names], "importance": gb.named_steps["m"].feature_importances_})
imp = imp.sort_values("importance", ascending=False).head(10).round(4)
imp.to_csv(out + "feature_importance.csv", index=False)
# decile lift
te = Xte.copy(); te["p"] = gb.predict_proba(Xte)[:, 1]; te["y"] = yte.values
te["decile"] = pd.qcut(te.p.rank(method="first"), 10, labels=range(1, 11)).astype(int)
dl = te.groupby("decile").y.mean().reset_index(); dl["lift_vs_avg"] = (dl.y / te.y.mean()).round(2); dl.y = dl.y.round(4)
dl.to_csv(out + "decile_lift.csv", index=False)
json.dump({"auc_logreg": round(auc_lr, 3), "auc_gradient_boosting": round(auc_gb, 3), "base_rate": round(base_rate, 4),
           "top_decile_lift": float(dl.lift_vs_avg.iloc[-1])}, open(out + "model.json", "w"), indent=2)
print(json.dumps(ab, indent=1)); print(auc_lr, auc_gb, dl.lift_vs_avg.iloc[-1]); print(funnel); print(pd.DataFrame(het))
