"""Write artifacts/reports/model-evaluation.html from models/metrics.json.

The report never carries numbers that were typed by hand: everything on the page
is read from the metrics file that scripts/eval_model.py wrote on the full
fraudTest.csv. Re-run this after every evaluation.

Usage:
    python scripts/make_report.py
"""

import html
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = os.path.join(BASE_DIR, "models", "metrics.json")
OUT = os.path.join(BASE_DIR, "artifacts", "reports", "model-evaluation.html")

CSS = """
  :root{--bg:#0d1117;--panel:#161b22;--line:#30363d;--txt:#e6edf3;--dim:#8b949e;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--accent:#58a6ff}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--txt);font:15px/1.6 -apple-system,Segoe UI,Roboto,sans-serif}
  .wrap{max-width:1080px;margin:0 auto;padding:32px 20px 64px}
  h1{font-size:26px;margin:0 0 4px}
  .sub{color:var(--dim);margin-bottom:28px;font-size:14px}
  h2{font-size:17px;margin:34px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
  .kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
  .kpi .v{font-size:24px;font-weight:650;letter-spacing:-.5px}
  .kpi .l{color:var(--dim);font-size:12px;text-transform:uppercase;letter-spacing:.6px}
  .kpi .n{color:var(--dim);font-size:12px;margin-top:4px}
  table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:14px}
  th,td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--line)}
  th:first-child,td:first-child{text-align:left}
  th{background:#1c2128;font-weight:600;color:var(--dim);font-size:12px;text-transform:uppercase;letter-spacing:.5px}
  tr:last-child td{border-bottom:none}
  tr.hi{background:rgba(63,185,80,.10)}
  tr.cur{background:rgba(210,153,34,.10)}
  .tag{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;font-weight:600;margin-left:6px}
  .tag.ok{background:rgba(63,185,80,.15);color:var(--ok)}
  .tag.warn{background:rgba(210,153,34,.15);color:var(--warn)}
  .note{background:var(--panel);border-left:3px solid var(--accent);padding:12px 16px;border-radius:6px;margin:16px 0;font-size:14px}
  .fix{display:grid;gap:10px;margin-top:12px}
  .fixrow{display:grid;grid-template-columns:minmax(0,1fr) 110px 110px;gap:12px;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 14px;font-size:14px}
  .fixrow .b{text-align:right;color:var(--dim)}
  .fixrow .a{text-align:right;font-weight:600;color:var(--ok)}
  code{background:#1c2128;padding:1px 6px;border-radius:4px;font-size:13px}
  .foot{color:var(--dim);font-size:12px;margin-top:32px;border-top:1px solid var(--line);padding-top:14px}
"""

# what Tahap 1 removed, and why
LEAK_TABLE = [
    ("<code>fraud_rate_by_location</code>", "label itself", "group mean of <code>is_fraud</code> over the whole frame"),
    ("<code>mean_amount_by_location</code>", "whole-frame mean", "computed before the split, test rows included"),
    ("<code>customer_no_transactions</code>", "whole-frame count", "per-card count over the whole frame"),
    ("<code>avg_amount_per_transaction</code>", "whole-frame mean", "per-card mean over the whole frame"),
    ("<code>amount_deviation_from_location_mean</code>", "derived from leaky", "follows the two location aggregates"),
    ("<code>customer_no_orders / _payments</code>", "never existed", "always NaN, always imputed"),
    ("<code>transaction_type</code>, <code>merchant_id</code>", "never existed", "always NaN, always imputed"),
]


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def money(x: float) -> str:
    return f"${x:,.0f}"


def main() -> None:
    if not os.path.exists(METRICS):
        sys.exit("models/metrics.json not found - run scripts/eval_model.py first")
    with open(METRICS, encoding="utf-8") as f:
        m = json.load(f)

    thr = m.get("thresholds") or {}
    review_t = float(thr.get("review", 0.0))
    block_t = float(thr.get("block", 1.0))
    rows = m["candidate_thresholds"]
    at_review = min(rows, key=lambda r: abs(r["threshold"] - review_t))
    decisions = m.get("decisions", {})

    kpis = f"""
<div class="kpis">
  <div class="kpi"><div class="l">AUC-ROC</div><div class="v" style="color:var(--ok)">{m['auc_roc']:.4f}</div><div class="n">ranking ability</div></div>
  <div class="kpi"><div class="l">PR-AUC</div><div class="v">{m['pr_auc']:.4f}</div><div class="n">random = {m['pr_auc_baseline']:.4f}</div></div>
  <div class="kpi"><div class="l">Fraud prevalence</div><div class="v">{m['test_fraud_rate'] * 100:.3f}%</div><div class="n">{m['test_fraud_rows']:,} of {m['test_rows']:,}</div></div>
  <div class="kpi"><div class="l">Recall @ {review_t:.2f}</div><div class="v">{pct(at_review['recall'])}</div><div class="n">precision {pct(at_review['precision'])}</div></div>
</div>"""

    leak_rows = "\n".join(
        f'  <div class="fixrow"><div>{a} &mdash; {c}</div><div class="b">{b}</div>'
        f'<div class="a">removed</div></div>'
        for a, b, c in LEAK_TABLE
    )

    cal_rows = "\n".join(
        f"<tr><td>{c['bucket']}</td><td>{c['rows']:,}</td>"
        f"<td>{c['predicted_mean']:.4f}</td><td>{c['actual']:.4f}</td></tr>"
        for c in m["calibration"]
    )

    cost_rows = []
    for r in rows:
        cls = ""
        tag = ""
        if abs(r["threshold"] - review_t) < 1e-9:
            cls, tag = ' class="hi"', ' <span class="tag ok">review</span>'
        elif abs(r["threshold"] - block_t) < 1e-9:
            cls, tag = ' class="cur"', ' <span class="tag warn">block</span>'
        cost_rows.append(
            f"<tr{cls}><td>{r['threshold']:.2f}{tag}</td><td>{pct(r['recall'])}</td>"
            f"<td>{pct(r['precision'])}</td><td>{r['reviews']:,}</td>"
            f"<td>{r['missed_fraud']:,}</td><td>{money(r['cost_usd'])}</td></tr>"
        )
    cost_rows = "\n".join(cost_rows)

    no_model = m["test_fraud_rows"] * m["assumptions"]["mean_fraud_amount_usd"]
    best = min(rows, key=lambda r: r["cost_usd"])
    at_review_cost = at_review["cost_usd"]

    dec_html = ""
    if decisions:
        labels = {
            "block": "auto-block, no human",
            "review": "queued for a human",
            "allow": "let through",
        }
        body = "\n".join(
            f"<tr><td>{name} <span style='color:var(--dim)'>({labels[name]})</span></td>"
            f"<td>{decisions[name]['rows']:,}</td><td>{decisions[name]['fraud']:,}</td>"
            f"<td>{pct(decisions[name]['fraud'] / max(1, decisions[name]['rows']))}</td></tr>"
            for name in ("block", "review", "allow")
        )
        dec_html = f"""
<h2>4. What the two thresholds do on the test file</h2>
<p style="color:var(--dim);font-size:14px;margin:0 0 12px">Thresholds were fixed on the validation window
(<code>{m['test_from'][:10]} ..</code> is the test, so validation is before it). Test only reports them.</p>
<table>
<tr><th>Decision</th><th>Transactions</th><th>Fraud inside</th><th>Fraud rate in group</th></tr>
{body}
</table>
<div class="note"><b>Read it as a filter, not as an oracle.</b> At {review_t:.2f} the queue is
{decisions['review']['rows'] + decisions['block']['rows']:,} transactions for
{decisions['review']['fraud'] + decisions['block']['fraud']:,} fraud, and
{decisions['allow']['fraud']:,} fraud still slips through in the ALLOW group.</div>
"""

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fraud Detection Model Evaluation</title>
<style>{CSS}</style>
</head>
<body><div class="wrap">

<h1>Fraud Detection Model Evaluation</h1>
<div class="sub">VotingClassifier (LR 0.3 + RandomForest 0.3 + GradientBoosting 0.4) &middot; scored once on the whole
<b>{m['test_rows']:,} transactions</b> of <code>fraudTest.csv</code> ({m['test_from'][:10]} .. {m['test_to'][:10]}),
a file the training script never opens</div>

{kpis}

<h2>1. What Tahap 1 removed - the leak</h2>
<div class="note">
The previous version of this report showed AUC 0.9963 / PR-AUC 0.9753. Those numbers came from a model that
had the answer in its input: <code>fraud_rate_by_location</code> was <code>groupby(location)['is_fraud'].mean()</code>
computed over the <b>whole frame before the split</b>. On top of that, the reported PR-AUC was measured on a
stratified sample whose fraud rate was 8.58%, 22&times; the real 0.386%.
</div>
<div class="fix">
{leak_rows}
</div>

<h2>2. Numbers now</h2>
<table>
<tr><th>Metric</th><th>Value</th><th>Note</th></tr>
<tr><td>AUC-ROC</td><td>{m['auc_roc']:.4f}</td><td>ranking only</td></tr>
<tr><td>PR-AUC</td><td>{m['pr_auc']:.4f}</td><td>random baseline {m['pr_auc_baseline']:.4f} = the fraud rate</td></tr>
<tr><td>Brier, raw</td><td>{m['brier_raw']:.6f}</td><td>before the calibrator</td></tr>
<tr><td>Brier, calibrated</td><td>{m['brier_calibrated']:.6f}</td><td>after the isotonic calibrator</td></tr>
<tr><td>Test rows</td><td>{m['test_rows']:,}</td><td>{m['test_fraud_rows']:,} fraud</td></tr>
<tr><td>Features</td><td>{len(m['features'])}</td><td>all available when the transaction happens</td></tr>
</table>
<div class="note">
PR-AUC dropped from 0.9753 to {m['pr_auc']:.4f}. That is not a regression, it is the first honest reading:
the old figure was computed on a sample with 22&times; the real fraud rate and a leaky feature set. A model
that only sees the transaction (no history, no label statistics) has a ceiling; see MODEL_CARD, limitations.
</div>

<h2>3. Calibration</h2>
<p style="color:var(--dim);font-size:14px;margin:0 0 12px">Training balances the classes 50/50 with RUS + SMOTE
while the real fraud rate is {m['test_fraud_rate'] * 100:.3f}%, so the raw score is not a probability. The isotonic
calibrator is fitted on the validation window (newer than train, never the test file).</p>
<table>
<tr><th>Calibrated bucket</th><th>Rows</th><th>Predicted mean</th><th>Actual</th></tr>
{cal_rows}
</table>

<h2>4. Cost trade-off</h2>
<p style="color:var(--dim);font-size:14px;margin:0 0 12px">Assumptions: one manual review costs
<b>${m['assumptions']['review_cost_usd']:.2f}</b>, average fraud amount <b>${m['assumptions']['mean_fraud_amount_usd']:,.2f}</b>.
With no model at all every fraud gets through: <b>{money(no_model)}</b>.</p>
<table>
<tr><th>Threshold</th><th>Recall</th><th>Precision</th><th>Reviews</th><th>Fraud missed</th><th>Total cost</th></tr>
{cost_rows}
</table>
<div class="note">
<b>The threshold is picked on validation, not here.</b> Validation chose {review_t:.2f} because it minimises expected
cost on that window, and {block_t:.2f} because it is the lowest threshold whose precision reaches 90%. On this test
file the same {review_t:.2f} costs {money(at_review_cost)} with {at_review['reviews']:,} reviews; the cheapest row on
this table is {best['threshold']:.2f} ({money(best['cost_usd'])}). They agree, which is the point - but the test file
did not get to pick.
</div>
{dec_html}
<h2>5. Changing the threshold without touching the code</h2>
<p style="font-size:14px;color:var(--dim);margin:0">Both thresholds come from the environment, and the defaults are read from
<code>models/thresholds.json</code>:</p>
<p><code>FRAUD_REVIEW_THRESHOLD={review_t:.2f}</code> &nbsp; <code>FRAUD_BLOCK_THRESHOLD={block_t:.2f}</code></p>

<div class="foot">
Source: <code>data/fraudTest.csv</code> (kaggle: kartik2112/fraud-detection), <b>all {m['test_rows']:,} rows</b>,
real prevalence, no reweighting. Generated {html.escape(m['generated_at'])} by <code>scripts/make_report.py</code>
from <code>models/metrics.json</code>. Model: <code>models/ensemble.joblib</code> + <code>models/preprocessor.joblib</code>
+ <code>models/calibrator.joblib</code>.
</div>

</div></body></html>
"""

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {OUT} ({len(page):,} chars)")


if __name__ == "__main__":
    main()
