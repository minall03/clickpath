"""Builds docs/index.html (a one-page decision memo) from the analysis outputs. Run: python site/build_site.py"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent
D = ROOT / "dashboard" / "data"
funnel = pd.read_csv(D / "funnel.csv"); dec = pd.read_csv(D / "decile_lift.csv"); seg = pd.read_csv(D / "ab_segments.csv")
ab = json.load(open(D / "ab_result.json")); mdl = json.load(open(D / "model.json"))
RED, INK = "#C8102E", "#111111"

def funnel_svg():
    names = {"Signed up": "Signed up", "viewed_product": "Viewed a product", "added_to_cart": "Added to cart", "started_checkout": "Started checkout", "purchased": "Purchased"}
    rows, W, X0, BW, H = [], 720, 170, 300, 46
    top = funnel.users.iloc[0]
    for i, r in funnel.iterrows():
        y = 10 + i * H; w = BW * r.users / top
        rows.append(f'<text x="0" y="{y+22}" class="lab">{names[r.step]}</text>')
        rows.append(f'<rect x="{X0}" y="{y+6}" width="{w:.1f}" height="26" fill="{INK}"/>')
        rows.append(f'<text x="{X0+w+8:.1f}" y="{y+24}" class="num">{int(r.users):,}  ({r.pct_of_signups}%)</text>')
        if i > 0:
            rows.append(f'<text x="{W-6}" y="{y-4}" text-anchor="end" class="drop">{100-r.step_conversion_pct:.0f}% leave here</text>')
    return f'<svg viewBox="0 0 {W} {20+5*H}" role="img" aria-label="Funnel from signup to purchase">{"".join(rows)}</svg>'

def forest_svg():
    lo, hi, m = ab["ci95_low_pp"], ab["ci95_high_pp"], ab["abs_lift_pp"]
    X = lambda v: 60 + (v + 1.0) / 2.5 * 600
    t = "".join(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="82" y2="90" stroke="{INK}"/><text x="{X(v):.1f}" y="106" text-anchor="middle" class="tick">{v:+.1f}</text>' for v in [-1, -.5, 0, .5, 1, 1.5])
    return (f'<svg viewBox="0 0 720 130" role="img" aria-label="Lift estimate with 95 percent interval crossing zero">'
            f'<line x1="60" x2="660" y1="82" y2="82" stroke="{INK}" stroke-width="1"/>{t}'
            f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="14" y2="82" stroke="{RED}" stroke-width="2" stroke-dasharray="5 4"/>'
            f'<text x="{X(0)-8:.1f}" y="26" text-anchor="end" class="tick">no effect</text>'
            f'<line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="52" y2="52" stroke="{INK}" stroke-width="8"/>'
            f'<rect x="{X(m)-9:.1f}" y="43" width="18" height="18" fill="#fff" stroke="{INK}" stroke-width="3"/>'
            f'<text x="{X(m):.1f}" y="36" text-anchor="middle" class="num">{m:+.2f} pp</text>'
            f'<text x="60" y="126" class="tick">&#8592; worse</text><text x="660" y="126" text-anchor="end" class="tick">better &#8594;   (percentage points)</text></svg>')

def power_svg():
    need, have = ab["n_needed_per_arm_for_observed_lift"], ab["control_users"]; W = 560
    return (f'<svg viewBox="0 0 720 96" role="img" aria-label="Users collected versus users needed"><rect x="0" y="22" width="{W}" height="26" fill="none" stroke="{INK}" stroke-width="2"/>'
            f'<rect x="0" y="22" width="{W*have/need:.1f}" height="26" fill="{INK}"/><text x="0" y="14" class="lab">collected per group: {have:,}</text>'
            f'<text x="{W}" y="72" text-anchor="end" class="lab">needed to be sure: {need:,}</text>'
            f'<text x="{W*have/need+8:.1f}" y="40" class="num" fill="{INK}">{100*have/need:.0f}%</text></svg>')

def decile_svg():
    W, H, bw = 720, 170, 52; mx = dec.lift_vs_avg.max(); bars = []
    for i, r in dec.iterrows():
        h = 120 * r.lift_vs_avg / mx; x = 20 + i * 68; col = RED if r.decile == 10 else INK
        bars.append(f'<rect x="{x}" y="{140-h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/><text x="{x+bw/2}" y="158" text-anchor="middle" class="tick">{int(r.decile)}</text>'
                    f'<text x="{x+bw/2}" y="{132-h:.1f}" text-anchor="middle" class="tick">{r.lift_vs_avg:.1f}x</text>')
    return f'<svg viewBox="0 0 {W} {H+10}" role="img" aria-label="Purchase rate by model score decile, relative to average">{"".join(bars)}</svg>'

seg_rows = "".join(f"<tr><td>{r.segment}</td><td>{r.dimension}</td><td class='r'>{100*r.control:.1f}%</td><td class='r'>{100*r.treatment:.1f}%</td><td class='r'>{r.lift_pp:+.2f}</td></tr>" for r in seg.itertuples())

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ClickPath: decision memo</title><meta name="description" content="A/B test readout on simulated e-commerce data: do not ship yet.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&display=swap" rel="stylesheet">
<style>
:root{{--ink:{INK};--red:{RED};--paper:#FFFFFF;--rule:#111}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--paper);color:var(--ink);font:18px/1.6 'Courier Prime','Courier New',monospace}}
main{{max-width:780px;margin:0 auto;padding:56px 24px 96px}}
.head{{border-top:6px solid var(--ink);border-bottom:2px solid var(--ink);padding:18px 0;margin-bottom:40px;position:relative}}
.head dl{{display:grid;grid-template-columns:90px 1fr;margin:0;gap:2px 0}} .head dt{{font-weight:700}} .head dd{{margin:0}}
.stamp{{position:absolute;right:-6px;top:-26px;transform:rotate(-7deg);border:5px solid var(--red);color:var(--red);padding:2px 16px;font-weight:700;font-size:44px;letter-spacing:.04em;line-height:1.15;background:rgba(255,255,255,.85);text-align:center}}
.stamp small{{display:block;font-size:14px;letter-spacing:.12em;font-weight:400}}
h1{{font-size:40px;line-height:1.1;margin:0 0 6px;max-width:22ch}}
h2{{font-size:22px;margin:56px 0 8px;border-bottom:2px solid var(--ink);padding-bottom:4px}}
p{{margin:0 0 16px;max-width:66ch}} .big{{font-size:20px}}
svg{{width:100%;height:auto;display:block;margin:18px 0 8px}} svg .lab,svg .num{{font:16px 'Courier Prime',monospace;fill:var(--ink)}} svg .num{{font-weight:700}}
svg .tick{{font:13px 'Courier Prime',monospace;fill:#444}} svg .drop{{font:14px 'Courier Prime',monospace;fill:var(--red);font-weight:700}}
table{{width:100%;border-collapse:collapse;font-size:15px;margin:10px 0}} th,td{{text-align:left;padding:4px 8px 4px 0;border-bottom:1px solid #bbb}} th{{border-bottom:2px solid var(--ink)}} .r{{text-align:right}}
.note{{border:2px solid var(--ink);padding:12px 16px;margin:18px 0;max-width:66ch;font-size:16px}} .note b{{color:var(--red)}}
footer{{margin-top:64px;border-top:2px solid var(--ink);padding-top:12px;font-size:15px}} a{{color:var(--ink)}} a:hover{{color:var(--red)}}
@media(max-width:600px){{.stamp{{position:static;transform:rotate(-3deg);margin:0 0 14px;font-size:32px;display:inline-block}} h1{{font-size:30px}} body{{font-size:16px}}}}
</style></head><body><main>
<header class="head">
<div class="stamp">NOT PROVEN<small>do not ship yet</small></div>
<dl><dt>TO</dt><dd>Head of Product (imaginary)</dd><dt>FROM</dt><dd>Minal, analytics</dd><dt>RE</dt><dd>Did the new checkout raise purchases?</dd><dt>DATA</dt><dd>40,000 simulated signups. Not real company results.</dd></dl>
</header>
<h1>The redesign might help, but we cannot tell yet.</h1>
<p class="big">Conversion went from {100*ab['control_conv']:.2f}% to {100*ab['treatment_conv']:.2f}% with the new checkout. That gap is small enough to be luck, so my recommendation is to keep the test running.</p>

<h2>Where shoppers leave</h2>
<p>Most of the loss is before checkout. Only about one in three people who view a product adds it to a cart. If we want a bigger win, test that step.</p>
{funnel_svg()}

<h2>Did the new checkout work?</h2>
<p>The estimated lift is {ab['abs_lift_pp']:+.2f} percentage points ({ab['rel_lift_pct']}% more purchases). The 95% range runs from {ab['ci95_low_pp']:+.2f} to {ab['ci95_high_pp']:+.2f}, and it crosses zero, so "no effect" is still possible (p = {ab['p_value']}).</p>
{forest_svg()}
<p>We have {ab['control_users']:,} users per group. To be sure of a lift this small we need about {ab['n_needed_per_arm_for_observed_lift']:,}.</p>
{power_svg()}
<div class="note"><b>Checks that passed:</b> the groups were split evenly (sample-ratio p = {ab['srm_p_value']}), so the test itself looks fair. It is just too small.</div>
<p>Splitting by segment looks tempting, but with eight segments and a flat overall result, one will look good by chance. Treat this as a curiosity, not evidence.</p>
<table><tr><th>Segment</th><th>Type</th><th class="r">Old</th><th class="r">New</th><th class="r">Lift (pp)</th></tr>{seg_rows}</table>

<h2>Who is likely to buy</h2>
<p>A simple model ranks shoppers by purchase likelihood. The top tenth buy at {mdl['top_decile_lift']:.0f} times the average rate. Logistic regression (AUC {mdl['auc_logreg']}) scored the same as gradient boosting ({mdl['auc_gradient_boosting']}), so I would ship the simpler one.</p>
{decile_svg()}
<p>Bars show purchase rate relative to average, by score tenth. Caution: add-to-cart sits right before purchase, so the score is optimistic. In production, score earlier in the session.</p>

<h2>Limits</h2>
<p>The data is simulated, with a built-in effect so the method can be checked. There is one experiment, one metric, and no repeat visits modelled.</p>
<footer>Code, tests and method: <a href="https://github.com/minall03/clickpath">github.com/minall03/clickpath</a>. Interactive version: <a href="https://clickpath-ab.streamlit.app">clickpath-ab.streamlit.app</a>.</footer>
</main></body></html>"""
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")
print("built", len(html))
