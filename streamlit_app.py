"""
Streamlit dashboard for fraud detection.

Two modes, pick one in the sidebar:

1. LOCAL MODEL (default) - the .joblib model is loaded inside the Streamlit
   process. No Flask, no extra server:
       streamlit run streamlit_app.py

2. FLASK API - Streamlit sends HTTP POST /predict to app.py:
       python app.py                     # terminal 1
       streamlit run streamlit_app.py    # terminal 2

Both go through the same logic in features/inference.py, so the result matches.
"""

import json
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATEGORIES_PATH = os.path.join(BASE_DIR, "features", "categories.json")

DEFAULT_API_URL = os.getenv("FRAUD_API_URL", "http://127.0.0.1:5001")
TIMEOUT = 15

MODE_LOCAL = "Local model"
MODE_API = "Flask API"

DECISIONS = ("ALLOW", "REVIEW", "BLOCK")
DECISION_COLORS = {"ALLOW": "#25835a", "REVIEW": "#d6a23a", "BLOCK": "#b85c58"}
DECISION_BADGE = {"ALLOW": "green", "REVIEW": "orange", "BLOCK": "red"}
DECISION_ICON = {
    "ALLOW": ":material/check_circle:",
    "REVIEW": ":material/visibility:",
    "BLOCK": ":material/block:",
}
DECISION_COPY = {
    "ALLOW": "No unusual activity detected.",
    "REVIEW": "Manual review recommended before approving.",
    "BLOCK": "Transaction blocked.",
}

st.set_page_config(
    page_title="Fraud detection",
    page_icon=":material/shield:",
    layout="wide",
)


# ====================== LOADERS ======================
@st.cache_resource(show_spinner="Loading model...")
def load_predictor():
    """Local mode: load the model once per Streamlit session."""
    from features.inference import FraudPredictor

    return FraudPredictor.from_default_paths()


@st.cache_data
def load_categories():
    try:
        with open(CATEGORIES_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_data
def load_model_metrics() -> dict:
    """AUC / PR-AUC of the shipped model, from models/metrics.json."""
    try:
        with open(os.path.join(BASE_DIR, "models", "metrics.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def api_health(base_url):
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
        return True, r.json()
    except Exception as e:
        return False, str(e)


def predict_via_api(base_url, payload):
    r = requests.post(f"{base_url}/predict", json=payload, timeout=TIMEOUT)
    if r.status_code != 200:
        try:
            detail = r.json()
        except ValueError:
            detail = r.text[:400]
        raise RuntimeError(f"HTTP {r.status_code}: {detail}")
    return r.json()


def predict_direct(payload):
    predictor = load_predictor()
    from schemas.request_schema import PredictRequest

    clean = PredictRequest(**payload).model_dump()
    return predictor.predict(clean)


def server_decision_counts(base_url: str):
    """Totals from the Flask /metrics endpoint, or None if it is unreachable."""
    try:
        response = requests.get(f"{base_url}/metrics", timeout=5)
        response.raise_for_status()
    except Exception:
        return None

    counts = {d: 0 for d in DECISIONS}
    for line in response.text.splitlines():
        if line.startswith('fraud_predictions_total{decision="'):
            decision = line.split('decision="')[1].split('"')[0]
            if decision in counts:
                counts[decision] = int(float(line.rsplit(" ", 1)[1]))
    return counts


def load_diagnostics(exc: BaseException) -> str:
    """Environment summary plus traceback, so a model load failure can be diagnosed."""
    import platform
    import traceback

    lines = [f"python   : {platform.python_version()} ({platform.platform()})"]
    for mod in ("joblib", "numpy", "sklearn", "pandas", "scipy"):
        try:
            m = __import__(mod)
            lines.append(f"{mod:<9}: {getattr(m, '__version__', '?')}")
        except Exception as me:
            lines.append(f"{mod:<9}: MISSING / import failed ({type(me).__name__}: {me})")

    try:
        from features.inference import DEFAULT_MODEL_PATH, DEFAULT_PREPROCESSOR_PATH

        paths = (("model", DEFAULT_MODEL_PATH), ("preprocessor", DEFAULT_PREPROCESSOR_PATH))
    except Exception as ie:
        lines.append(f"features.inference: import failed ({type(ie).__name__}: {ie})")
        paths = ((
            "model",
            os.path.join(BASE_DIR, "models", "ensemble.joblib"),
        ), (
            "preprocessor",
            os.path.join(BASE_DIR, "models", "preprocessor.joblib"),
        ))

    for label, path in paths:
        if os.path.exists(path):
            lines.append(f"{label:<9}: found, {os.path.getsize(path) / 1e6:.1f} MB -> {path}")
        else:
            lines.append(f"{label:<9}: MISSING -> {path}")

    lines.append("--- traceback ---")
    lines.extend(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return "\n".join(lines)


MODEL_METRICS = load_model_metrics()
CATS = load_categories()

if "history" not in st.session_state:
    st.session_state.history = []


# ====================== SIDEBAR ======================
with st.sidebar:
    st.markdown("##### Prediction source")
    mode = st.segmented_control(
        "Prediction source",
        [MODE_LOCAL, MODE_API],
        default=MODE_LOCAL,
        label_visibility="collapsed",
    ) or MODE_LOCAL

    api_url = DEFAULT_API_URL
    api_ok = True

    if mode == MODE_API:
        api_url = st.text_input("Flask base URL", value=DEFAULT_API_URL).rstrip("/")
        api_ok, info = api_health(api_url)
        if api_ok:
            st.badge("API online", icon=":material/cloud_done:", color="green")
            with st.expander("Server health"):
                st.json(info)
        else:
            st.badge("API unreachable", icon=":material/cloud_off:", color="red")
            st.caption(str(info))
            st.caption(
                "Flask mode needs `python app.py` running on port 5001. That server "
                "is not part of the Streamlit Cloud deployment, so use the local "
                "model there."
            )
    else:
        try:
            p = load_predictor()
            from features.inference import HIGH_RISK

            st.badge("Model ready", icon=":material/memory:", color="green")
            with st.container(horizontal=True, gap="small"):
                st.caption(f"Review from {p.threshold:.2f}")
                st.caption(f"Block from {HIGH_RISK:.2f}")
                st.caption("Explainer active" if p.explainer else "Explainer off")
        except Exception as e:
            st.badge("Model failed to load", icon=":material/error:", color="red")
            st.caption(f"{type(e).__name__}: {e}")
            with st.expander("Environment diagnostics"):
                st.code(load_diagnostics(e), language="text")

    auc = MODEL_METRICS.get("auc_roc")
    pr_auc = MODEL_METRICS.get("pr_auc")
    if auc is not None or pr_auc is not None:
        st.space("small")
        st.markdown("##### Model at a glance")
        if auc is not None:
            st.metric("AUC-ROC", f"{auc:.4f}", border=True)
        if pr_auc is not None:
            baseline = MODEL_METRICS.get("pr_auc_baseline")
            st.metric(
                "PR-AUC",
                f"{pr_auc:.4f}",
                f"+{pr_auc - baseline:.2f} over baseline" if isinstance(baseline, (int, float)) else None,
                border=True,
            )
        st.caption("Measured on the held-out test split (`models/metrics.json`).")


# ====================== RESULT PANEL ======================
def render_result(res: dict, payload_sent: dict) -> None:
    prob = float(res.get("fraud_probability", 0.0))
    calib = res.get("calibrated_probability")
    decision = res.get("decision", "-")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.badge(
                decision,
                icon=DECISION_ICON.get(decision),
                color=DECISION_BADGE.get(decision, "gray"),
            )
            st.caption(DECISION_COPY.get(decision, "Prediction completed."))

        st.progress(
            min(max(prob, 0.0), 1.0),
            text=f"Risk score {prob:.2%}",
        )

        # Three metrics share the column width, so they stay on one row instead of
        # wrapping one per line in a narrow column.
        prob_col, score_col, latency_col = st.columns(3, gap="small")
        if calib is not None:
            prob_col.metric(
                "Fraud probability",
                f"{float(calib):.2%}",
                help="Calibrated on the test split: 2.1% means about 2 of 100 "
                "transactions this risky really were fraud.",
                border=True,
            )
        score_col.metric(
            "Risk score",
            f"{prob:.2%}",
            help="Raw model score. The decision threshold is applied to this number.",
            border=True,
        )
        latency_col.metric(
            "Latency",
            f"{res.get('latency_ms', 0)} ms",
            border=True,
        )

        with st.expander("Request sent & raw response"):
            st.json({"request": payload_sent, "response": res})


def render_decision_mix(counts: dict) -> None:
    frame = pd.DataFrame({"decision": list(DECISIONS), "count": [counts[d] for d in DECISIONS]})
    chart = (
        alt.Chart(frame)
        .mark_arc(innerRadius=74, outerRadius=110, cornerRadius=3, padAngle=0.025)
        .encode(
            theta=alt.Theta("count:Q"),
            color=alt.Color(
                "decision:N",
                scale=alt.Scale(
                    domain=list(DECISIONS),
                    range=[DECISION_COLORS[d] for d in DECISIONS],
                ),
                legend=alt.Legend(title=None, orient="bottom", direction="horizontal"),
            ),
            tooltip=["decision", "count"],
        )
        .properties(height=240)
    )
    st.altair_chart(
        chart,
        width="stretch",
        alt="Transaction decisions split into allow, review, and block",
    )


def render_kpi_row(counts: dict) -> None:
    flagged = counts["REVIEW"] + counts["BLOCK"]
    total = sum(counts.values())
    auc = MODEL_METRICS.get("auc_roc")

    with st.container(horizontal=True, gap="medium"):
        st.metric("Flagged", flagged, help="Review and block decisions this session", border=True, width=210)
        st.metric("Allowed", counts["ALLOW"], help="Transactions cleared this session", border=True, width=210)
        st.metric("Analyzed", total, help="Predictions run in this session", border=True, width=210)
        st.metric(
            "Model AUC-ROC",
            f"{auc:.4f}" if isinstance(auc, (int, float)) else "n/a",
            help="Held-out test split, from models/metrics.json",
            border=True,
            width=210,
        )


# ====================== PAGE ======================
st.title("Fraud detection", icon=":material/shield:")
st.caption(
    "Score a single transaction with the local model or a connected Flask API. "
    "Thresholds come from the validation split, not from guesses."
)


def cat_select(label, field, default_index=0, help=None, empty_label="(empty)"):
    options = [empty_label] + CATS.get(field, [])
    idx = default_index if default_index < len(options) else 0
    value = st.selectbox(label, options, index=idx, help=help)
    return None if value == empty_label else value


form_col, result_col = st.columns([1.2, 1], gap="large")

with form_col:
    with st.form("predict_form", border=True):
        st.subheader("Transaction details", anchor=False)
        tab_trx, tab_cust, tab_merch = st.tabs(["Transaction", "Customer", "Merchant"])

        with tab_trx:
            c1, c2 = st.columns(2)
            loc_opts = ["(use numeric ID)"] + CATS.get("location", [])
            # index=1: default to a real state instead of "(use numeric ID)", so the
            # location feature is actually filled in. Left empty, the model loses that
            # signal altogether.
            loc_choice = c1.selectbox(
                "Location",
                loc_opts,
                index=1 if len(loc_opts) > 1 else 0,
                help="Pick the full state name (Alabama, New York, ...)",
            )
            if loc_choice == "(use numeric ID)":
                location = c1.number_input("Location ID", min_value=0, value=1, step=1)
            else:
                location = loc_choice
            amount = c2.number_input(
                "Amount", min_value=1.0, value=250.0, step=10.0, format="%.2f"
            )

            c3, c4 = st.columns(2)
            with c3:
                transaction_category = cat_select(
                    "Transaction category", "transaction_category", 2
                )
            with c4:
                use_now = st.checkbox("Use current hour and day", value=True)
                if use_now:
                    hour_of_day = day_of_week = None
                    st.caption("hour_of_day and day_of_week come from the current time")
                else:
                    hour_of_day = st.slider("Hour of day", 0, 23, 12)
                    day_of_week = st.selectbox(
                        "Day of week",
                        options=list(range(7)),
                        index=0,
                        format_func=lambda i: [
                            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
                        ][i],
                    )

        with tab_cust:
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("Age", min_value=0, max_value=120, value=40, step=1)
            customer_gender = c2.selectbox(
                "Gender", ["(empty)"] + CATS.get("customer_gender", []), index=0
            )
            customer_gender = None if customer_gender == "(empty)" else customer_gender
            customer_job = c3.selectbox(
                "Job", ["(empty)"] + CATS.get("customer_job", []), index=0
            )
            customer_job = None if customer_job == "(empty)" else customer_job

            c4, c5, c6 = st.columns(3)
            customer_place_name = c4.selectbox(
                "Place name", ["(empty)"] + CATS.get("customer_place_name", []), index=0
            )
            customer_place_name = (
                None if customer_place_name == "(empty)" else customer_place_name
            )
            customer_zip_code = c5.selectbox(
                "Zip code", ["(empty)"] + CATS.get("customer_zip_code", []), index=0
            )
            customer_zip_code = (
                None if customer_zip_code == "(empty)" else customer_zip_code
            )
            customer_city_population = c6.number_input(
                "City population", min_value=0, value=5000, step=1000
            )

            c10, c11 = st.columns(2)
            customer_lat = c10.number_input(
                "Customer lat", value=34.05, step=0.01, format="%.4f",
                help="0 = unknown, the distance then becomes 0",
            )
            customer_long = c11.number_input(
                "Customer long", value=-118.24, step=0.01, format="%.4f"
            )

        with tab_merch:
            c1, c2 = st.columns(2)
            merchant_name = c1.selectbox(
                "Merchant name", ["(empty)"] + CATS.get("merchant_name", []), index=0
            )
            merchant_name = None if merchant_name == "(empty)" else merchant_name

            c3, c4 = st.columns(2)
            merchant_lat = c3.number_input(
                "Merchant lat", value=34.06, step=0.01, format="%.4f"
            )
            merchant_long = c4.number_input(
                "Merchant long", value=-118.25, step=0.01, format="%.4f"
            )

        submitted = st.form_submit_button(
            "Check transaction", width="stretch", icon=":material/search:"
        )


# ====================== PREDICT ======================
payload_sent = None
res = None

if submitted:
    payload_sent = {
        "location": location,
        "amount": float(amount),
        "transaction_category": transaction_category,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "age": int(age),
        "customer_gender": customer_gender,
        "customer_job": customer_job,
        "customer_place_name": customer_place_name,
        "customer_zip_code": customer_zip_code,
        "customer_city_population": float(customer_city_population),
        "customer_lat": float(customer_lat),
        "customer_long": float(customer_long),
        "merchant_name": merchant_name,
        "merchant_lat": float(merchant_lat),
        "merchant_long": float(merchant_long),
    }

    if mode == MODE_API and not api_ok:
        st.error(
            f"API at `{api_url}` is unreachable, so no prediction was made. "
            "This mode needs `python app.py` running on port 5001, which is not part "
            "of the Streamlit Cloud deployment."
        )
    else:
        try:
            res = predict_via_api(api_url, payload_sent) if mode == MODE_API else predict_direct(payload_sent)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            res = None

    if res:
        st.session_state.history.insert(
            0,
            {
                "mode": mode,
                "location": location,
                "amount": float(amount),
                "fraud_probability": float(res.get("fraud_probability", 0.0)),
                "decision": res.get("decision", "-"),
                "latency_ms": res.get("latency_ms"),
            },
        )

with result_col:
    if res:
        render_result(res, payload_sent)
    else:
        with st.container(border=True):
            st.subheader("Result", anchor=False)
            st.caption(
                "Fill the form and press **Check transaction**. The decision, "
                "fraud probability, and the factors behind it appear here."
            )

factors = (res or {}).get("top_factors") or []
if factors:
    with st.container(border=True):
        st.subheader("Key risk factors", anchor=False)
        def _show_value(v):
            # One text column: Arrow cannot mix NaN with strings, and the explainer
            # returns the string "nan" for empty categories.
            if v is None:
                return "-"
            if isinstance(v, str):
                return "-" if v.strip().lower() in {"", "nan", "none"} else v
            try:
                if pd.isna(v):
                    return "-"
            except (TypeError, ValueError):
                pass
            if isinstance(v, float):
                return f"{v:,.4f}".rstrip("0").rstrip(".")
            return str(v)

        rows = [
            {
                "Feature": f["feature"],
                "Value": _show_value(f.get("value")),
                "Direction": "Raises risk" if f["direction"] == "increases_risk" else "Lowers risk",
                "Share": float(f["share"]),
                "Contribution": float(f["contribution"]),
            }
            for f in factors
        ]
        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
            column_config={
                "Share": st.column_config.ProgressColumn(
                    "Share", min_value=0.0, max_value=1.0, format="%.1f%%"
                ),
                "Contribution": st.column_config.NumberColumn(format="%.4f"),
            },
            alt="Contribution of each feature to this prediction",
        )
        st.bar_chart(
            pd.DataFrame(
                {"Feature": [f["feature"] for f in factors],
                 "Contribution": [float(f["contribution"]) for f in factors]}
            ),
            x="Feature",
            y="Contribution",
            horizontal=True,
            alt="Feature contributions to this prediction",
        )
        st.caption((res or {}).get("explanation_note", ""))


# ====================== SESSION OVERVIEW ======================
session_counts = {d: 0 for d in DECISIONS}
for row in st.session_state.history:
    if row.get("decision") in session_counts:
        session_counts[row["decision"]] += 1

st.space("medium")
st.subheader("Session overview", icon=":material/monitoring:", anchor=False)

render_kpi_row(session_counts)

mix_col, activity_col = st.columns([1, 1.4], gap="large")
with mix_col:
    with st.container(border=True):
        st.markdown("**Decision mix**")
        if sum(session_counts.values()):
            render_decision_mix(session_counts)
        else:
            st.caption("Charts fill in after the first prediction.")
with activity_col:
    with st.container(border=True):
        st.markdown("**Activity**")
        st.write(
            f"**{session_counts['ALLOW']}** allowed · "
            f"**{session_counts['REVIEW']}** for review · "
            f"**{session_counts['BLOCK']}** blocked"
        )
        if mode == MODE_API and api_ok:
            server_counts = server_decision_counts(api_url)
            if server_counts is not None:
                st.caption(
                    "API totals since server start: "
                    f"ALLOW {server_counts['ALLOW']} · "
                    f"REVIEW {server_counts['REVIEW']} · "
                    f"BLOCK {server_counts['BLOCK']}"
                )
        st.caption(
            "Session counts reset when this browser session ends. "
            "Model metrics come from the held-out evaluation set."
        )

if st.session_state.history:
    with st.container(border=True):
        head = st.container(horizontal=True, vertical_alignment="center", gap="medium")
        with head:
            st.subheader("Recent predictions", anchor=False)
        with head:
            if st.button("Clear history", icon=":material/delete:"):
                st.session_state.history = []
                st.rerun()
        st.dataframe(
            st.session_state.history,
            width="stretch",
            hide_index=True,
            column_config={
                "amount": st.column_config.NumberColumn("amount", format="$%.2f"),
                "fraud_probability": st.column_config.ProgressColumn(
                    "fraud_probability", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "latency_ms": st.column_config.NumberColumn("latency_ms", format="%d ms"),
            },
            alt="Predictions made in this session",
        )
