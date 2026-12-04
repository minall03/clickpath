"""Generate a synthetic e-commerce event log with a built-in A/B test.

The data is SIMULATED (no public dataset was used). The generator plants a known
effect (+4.5pp on the final checkout step, ~+0.3-0.4pp overall) so the analysis can be
checked against ground truth. Seeded, so results are reproducible.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 40000
START = pd.Timestamp("2026-09-01")

users = pd.DataFrame({
    "user_id": np.arange(N),
    "signup_date": START + pd.to_timedelta(rng.integers(0, 28, N), unit="D"),
    "channel": rng.choice(["organic", "paid_search", "social", "email", "referral"], N, p=[.35, .25, .2, .12, .08]),
    "device": rng.choice(["mobile", "desktop", "tablet"], N, p=[.62, .32, .06]),
    "country": rng.choice(["IN", "US", "UK", "DE", "AE"], N, p=[.5, .2, .12, .1, .08]),
})
users["variant"] = rng.choice(["control", "treatment"], N)  # 50/50 randomised

# funnel probabilities depend on channel/device; treatment lifts the final step
ch_boost = users.channel.map({"organic": 0, "paid_search": -.02, "social": -.03, "email": .04, "referral": .05})
dev_pen = users.device.map({"mobile": -.03, "desktop": .03, "tablet": 0})
base = 0.60 + ch_boost + dev_pen
p_view = np.clip(base, .2, .95)
p_cart = np.clip(.35 + ch_boost / 2 + dev_pen / 2, .05, .9)
p_checkout = np.clip(.55 + dev_pen, .2, .9)
p_purchase = np.clip(.62 + dev_pen + np.where(users.variant == "treatment", .045, 0), .2, .95)

v = rng.random(N) < p_view
c = v & (rng.random(N) < p_cart)
k = c & (rng.random(N) < p_checkout)
p = k & (rng.random(N) < p_purchase)

users["viewed_product"] = v
users["added_to_cart"] = c
users["started_checkout"] = k
users["purchased"] = p
users["revenue"] = np.where(p, np.round(rng.gamma(4, 22, N), 2), 0.0)

# retention: purchasers return more; D7 / D14 flags
ret_p = .12 + .10 * v + .18 * p + .03 * (users.channel == "email")
users["returned_d7"] = rng.random(N) < np.clip(ret_p, 0, .9)
users["returned_d14"] = users.returned_d7 & (rng.random(N) < .6)
users["sessions_first_week"] = 1 + rng.poisson(np.where(users.returned_d7, 2.5, .3))
users["pages_viewed"] = 1 + rng.poisson(2 + 4 * v + 2 * c)

users.to_csv("../data/users.csv", index=False)
print(users.shape, "overall conversion", round(users.purchased.mean(), 4))
