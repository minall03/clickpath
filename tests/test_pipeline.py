import json
from pathlib import Path
import pandas as pd

D = Path(__file__).parent.parent / "dashboard" / "data"
U = Path(__file__).parent.parent / "data" / "users.csv"

def test_funnel_is_monotonic():
    f = pd.read_csv(D / "funnel.csv")
    assert f.users.is_monotonic_decreasing

def test_ab_ci_contains_estimate():
    ab = json.load(open(D / "ab_result.json"))
    assert ab["ci95_low_pp"] <= ab["abs_lift_pp"] <= ab["ci95_high_pp"]

def test_randomisation_is_clean():
    assert json.load(open(D / "ab_result.json"))["srm_p_value"] > 0.01

def test_no_leakage_features():
    imp = pd.read_csv(D / "feature_importance.csv")
    assert not imp.feature.isin(["purchased", "revenue", "started_checkout"]).any()

def test_users_schema():
    u = pd.read_csv(U)
    assert u.user_id.is_unique and set(u.variant) == {"control", "treatment"}
