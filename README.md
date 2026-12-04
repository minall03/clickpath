# ClickPath: product analytics, A/B testing and propensity modelling

**Live dashboard:** https://clickpath-ab.streamlit.app  
**Case study page:** https://minall03.github.io/clickpath/

**Question:** where do shoppers drop out, did a checkout redesign actually help, and who is likely to buy?

> Data is **simulated** (40,000 signups; seeded generator in `analysis/generate_data.py`) with a known planted effect, so every method can be checked against ground truth. These are not real company results.

## Findings
- **Funnel:** 100% signups, 59.4% view a product, 20.4% add to cart, 11.2% start checkout, 7.1% buy. Biggest drop: view to cart (34% step conversion).
- **A/B test (checkout redesign):** conversion 6.91% to 7.33% (+0.42 pp, +6% relative), p = 0.106, 95% CI -0.09 to +0.92 pp. **Not significant, so the right call is to extend the test** (about 60k users per arm needed, test had about 20k). Sample-ratio check passed.
- **Propensity model:** logistic regression AUC 0.946, gradient boosting 0.946. No gain from the complex model, so ship the simple one. Top-decile lift 6x.

## What this shows
Funnel and cohort analysis, a properly framed experiment (SRM check, confidence interval, power, no peeking at segments), and a leakage-aware model comparison, with the limits stated.

## Pipeline
```
generate_data.py -> data/users.csv -> analyze.py -> dashboard/data/*.csv|json -> Streamlit app
                                         |-> funnel + segments + cohorts
                                         |-> A/B test (z-test, CI, SRM, power)
                                         '-> propensity model (LogReg vs GBM)
```

## Project tree
```
clickpath/
  analysis/   generate_data.py, analyze.py
  data/       users.csv (simulated)
  dashboard/  app.py, data/ (small outputs the app reads)
  tests/      test_pipeline.py
  .github/workflows/ci.yml
```

## Data dictionary (users.csv)
| column | meaning |
|---|---|
| user_id | unique signup |
| signup_date, channel, device, country | acquisition attributes |
| variant | A/B arm (control / treatment), randomised 50/50 |
| viewed_product, added_to_cart, started_checkout, purchased | funnel step flags |
| revenue | order value, 0 if no purchase |
| returned_d7, returned_d14 | came back within 7 / 14 days |
| sessions_first_week, pages_viewed | early engagement |

## Structure
`analysis/generate_data.py` simulate | `analysis/analyze.py` funnel, retention, A/B, model | `dashboard/` Streamlit app

Run: `cd analysis && python generate_data.py && python analyze.py`, then `streamlit run dashboard/app.py`.

## Limits
Simulated data; one experiment; the model uses behaviour close to purchase, so the AUC is optimistic.

Tests: `pytest -q` (run by CI together with a dashboard smoke test).
