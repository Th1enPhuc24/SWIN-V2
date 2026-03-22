"""
ui/app.py — Streamlit Credit Assessment Dashboard
Supports both Demo Personas and Custom User Input.
Theme-aware CSS: works on both Light and Dark mode.
"""

import sys
import os
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import streamlit as st
import httpx
import json
import time
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CreditAgent — AI Credit Assessment",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://localhost:8000"

# ── Theme-aware CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --card-bg: #ffffff;
    --card-border: #e2e8f0;
    --card-shadow: rgba(0,0,0,0.05);
    --text-primary: #1e293b;
    --text-secondary: #64748b;
    --text-muted: #94a3b8;
    --bg-main: #f8fafc;
    --gauge-bg: #f1f5f9;
    --step-bg: #ffffff;
    --report-bg: #ffffff;
}

@media (prefers-color-scheme: dark) {
    :root {
        --card-bg: #1e293b;
        --card-border: #334155;
        --card-shadow: rgba(0,0,0,0.3);
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --bg-main: #0f172a;
        --gauge-bg: #1e293b;
        --step-bg: #1e293b;
        --report-bg: #1e293b;
    }
}

/* Streamlit dark mode detection */
[data-testid="stAppViewContainer"][data-theme="dark"],
.stApp[data-theme="dark"],
[data-theme="dark"] {
    --card-bg: #1e293b;
    --card-border: #334155;
    --card-shadow: rgba(0,0,0,0.3);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --bg-main: #0f172a;
    --gauge-bg: #1e293b;
    --step-bg: #1e293b;
    --report-bg: #1e293b;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.metric-card {
    background: var(--card-bg, #ffffff);
    box-shadow: 0 4px 6px -1px var(--card-shadow, rgba(0,0,0,0.05));
    border: 1px solid var(--card-border, #e2e8f0);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin: 8px 0;
    color: var(--text-primary, #1e293b);
}

.metric-card h3 {
    color: var(--text-primary, #1e293b) !important;
}

.metric-card p {
    color: var(--text-secondary, #64748b) !important;
}

.metric-card .label {
    color: var(--text-secondary, #64748b);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.score-display {
    font-size: 72px;
    font-weight: 700;
    line-height: 1;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.badge-approve {
    background: linear-gradient(135deg, #10b981, #059669);
    color: white !important;
    padding: 12px 32px;
    border-radius: 50px;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 2px;
    display: inline-block;
    box-shadow: 0 0 30px rgba(16,185,129,0.4);
}

.badge-escalate {
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: white !important;
    padding: 12px 32px;
    border-radius: 50px;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 2px;
    display: inline-block;
    box-shadow: 0 0 30px rgba(245,158,11,0.4);
}

.badge-deny {
    background: linear-gradient(135deg, #ef4444, #dc2626);
    color: white !important;
    padding: 12px 32px;
    border-radius: 50px;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 2px;
    display: inline-block;
    box-shadow: 0 0 30px rgba(239,68,68,0.4);
}

.thin-file-banner {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 12px;
    padding: 16px 24px;
    margin: 16px 0;
    border-left: 4px solid #a78bfa;
    color: white !important;
    font-size: 16px;
    font-weight: 600;
    box-shadow: 0 0 20px rgba(99,102,241,0.3);
}

.agent-step {
    background: var(--step-bg, #ffffff);
    border: 1px solid var(--card-border, #e2e8f0);
    border-radius: 10px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 14px;
    color: var(--text-primary, #1e293b);
}

.agent-step b {
    color: var(--text-primary, #1e293b) !important;
}

.agent-step span {
    color: var(--text-secondary, #64748b) !important;
}

.agent-done { border-left: 3px solid #10b981; }
.agent-override { border-left: 3px solid #f59e0b; }
.agent-running { border-left: 3px solid #3b82f6; }

.sidebar-persona {
    background: var(--card-bg, #ffffff);
    box-shadow: 0 4px 6px -1px var(--card-shadow, rgba(0,0,0,0.05));
    border-radius: 12px;
    padding: 16px;
    margin: 8px 0;
    border: 1px solid var(--card-border, #e2e8f0);
    color: var(--text-primary, #1e293b);
}

.sidebar-persona small {
    color: var(--text-secondary, #64748b) !important;
}

.section-header {
    font-size: 13px;
    font-weight: 700;
    color: #6366f1;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 16px 0 8px 0;
    padding-bottom: 4px;
    border-bottom: 2px solid var(--card-border, #e2e8f0);
}

.report-box {
    background: var(--report-bg, #ffffff);
    border-radius: 12px;
    padding: 24px;
    border: 1px solid var(--card-border, #e2e8f0);
    color: var(--text-primary, #1e293b);
    line-height: 1.7;
    white-space: pre-wrap;
    font-size: 14px;
}

.credit-limit-info {
    text-align: center;
    color: var(--text-secondary, #64748b);
    font-size: 13px;
}

.credit-limit-info b {
    color: var(--text-primary, #1e293b) !important;
}

.score-value-financial {
    font-size: 32px;
    font-weight: 700;
    color: #3b82f6;
}

.score-value-alternative {
    font-size: 32px;
    font-weight: 700;
    color: #8b5cf6;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

PERSONA_LABELS = {
    "borrower_001": "Nguyen Van A — Strong Traditional",
    "borrower_002": "Tran Thi B — Thin-file Alternative",
    "borrower_003": "Le Van C — Borderline Case",
    "borrower_004": "Pham Van D — High Risk",
}

PERSONA_DESCRIPTIONS = {
    "borrower_001": "Business owner with strong bank history, low DTI, excellent payment record.",
    "borrower_002": "Self-employed rural woman with NO bank account — evaluated via utility + mobile data.",
    "borrower_003": "Employee with moderate DTI and some delinquency history.",
    "borrower_004": "Young self-employed with high DTI, poor payment history, multiple derogatory records.",
}


def get_decision_badge(decision: str) -> str:
    css_class = {
        "APPROVE": "badge-approve",
        "ESCALATE": "badge-escalate",
        "DENY": "badge-deny",
    }.get(decision, "badge-approve")
    icons = {"APPROVE": "✅", "ESCALATE": "⚠️", "DENY": "❌"}
    icon = icons.get(decision, "")
    return f'<div style="text-align:center; margin: 16px 0"><span class="{css_class}">{icon} {decision}</span></div>'


def get_score_color(score: int) -> str:
    if score >= 750:
        return "#10b981"
    elif score >= 600:
        return "#f59e0b"
    elif score >= 450:
        return "#ef4444"
    return "#7f1d1d"


def run_assessment(borrower_id: str) -> dict:
    try:
        with httpx.Client(timeout=120) as client:
            resp = client.post(f"{API_URL}/assess", json={"borrower_id": borrower_id})
            resp.raise_for_status()
            return resp.json()
    except httpx.ConnectError:
        st.error("Cannot connect to CreditAgent API. Please start the server:\n\n`uvicorn api.main:app --reload`")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def run_custom_assessment(payload: dict) -> dict:
    try:
        with httpx.Client(timeout=120) as client:
            resp = client.post(f"{API_URL}/assess-custom", json=payload)
            resp.raise_for_status()
            return resp.json()
    except httpx.ConnectError:
        st.error("Cannot connect to CreditAgent API. Please start the server:\n\n`uvicorn api.main:app --reload`")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def score_gauge(score: int, title: str) -> go.Figure:
    color = get_score_color(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": title, "font": {"size": 14}},
        number={"font": {"color": color, "size": 36}},
        gauge={
            "axis": {"range": [0, 1000]},
            "bar": {"color": color, "thickness": 0.3},
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, 449], "color": "#fef2f2"},
                {"range": [450, 599], "color": "#fffbeb"},
                {"range": [600, 749], "color": "#fefce8"},
                {"range": [750, 1000], "color": "#ecfdf5"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def shap_chart(shap_summary: dict, feature_names: list) -> go.Figure:
    if not shap_summary:
        return None

    items = [(k, v) for k, v in shap_summary.items() if k in feature_names]
    items.sort(key=lambda x: x[1])

    labels = [x[0].replace("_", " ").title() for x in items]
    values = [x[1] for x in items]
    colors = ["#10b981" if v < 0 else "#ef4444" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title={"text": "SHAP Feature Impact on Default Risk"},
        xaxis={"title": "SHAP Value", "gridcolor": "#334155"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=10, r=80, t=50, b=10),
    )
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 CreditAgent")
    st.markdown("*AI Multi-Agent Credit Assessment*")
    st.divider()

    input_mode = st.radio(
        "Input Mode",
        ["Demo Personas", "Custom Input"],
        index=0,
        horizontal=True,
    )

    if input_mode == "Demo Personas":
        selected_id = st.selectbox(
            "Select Borrower Persona",
            options=list(PERSONA_LABELS.keys()),
            format_func=lambda x: PERSONA_LABELS[x],
        )

        st.markdown(f"""
        <div class="sidebar-persona">
            <b>{PERSONA_LABELS[selected_id]}</b><br>
            <small>{PERSONA_DESCRIPTIONS[selected_id]}</small>
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        run_btn = st.button("🚀 Run Credit Assessment", type="primary", use_container_width=True)

    else:
        # ── Custom Input Form ────────────────────────────────────────────────
        st.markdown('<div class="section-header">👤 Personal Info</div>', unsafe_allow_html=True)
        user_name = st.text_input("Full Name", value="Nguyen Van Test")
        col_g, col_a = st.columns(2)
        with col_g:
            gender = st.selectbox("Gender", ["male", "female"])
        with col_a:
            age_group = st.selectbox("Age Group", ["18-25", "25-35", "35-45", "45+"])
        col_r, col_e = st.columns(2)
        with col_r:
            region = st.selectbox("Region", ["urban", "suburban", "rural"])
        with col_e:
            employment = st.selectbox("Employment", ["employee", "self_employed", "business_owner"])

        st.divider()
        st.markdown('<div class="section-header">🏦 Bank Account</div>', unsafe_allow_html=True)
        has_bank = st.checkbox("I have a bank account", value=True)

        if has_bank:
            monthly_income = st.slider("Monthly Income (VND)", 5_000_000, 200_000_000, 30_000_000, step=1_000_000, format="%d")
            loan_amnt = st.slider("Loan Amount (VND)", 5_000_000, 500_000_000, 50_000_000, step=5_000_000, format="%d")
            dti = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, step=0.05)
            on_time_rate = st.slider("Payment On-time Rate", 0.5, 1.0, 0.85, step=0.01)
            revol_util = st.slider("Credit Utilization", 0.0, 1.0, 0.40, step=0.05)
            int_rate = st.slider("Current Interest Rate (%)", 5.0, 30.0, 12.0, step=0.5)

            col_oa, col_pr = st.columns(2)
            with col_oa:
                open_acc = st.number_input("Open Accounts", 0, 20, 3)
            with col_pr:
                pub_rec = st.number_input("Public Records", 0, 10, 0)
            col_dl, col_iq = st.columns(2)
            with col_dl:
                delinq = st.number_input("Delinquencies (2yr)", 0, 10, 0)
            with col_iq:
                inq_6m = st.number_input("Inquiries (6mo)", 0, 10, 1)
            mort_acc = st.number_input("Mortgage Accounts", 0, 5, 0)

        st.divider()
        st.markdown('<div class="section-header">📱 Alternative Data (Optional)</div>', unsafe_allow_html=True)
        has_utility = st.checkbox("I have utility payment history", value=True)
        if has_utility:
            util_on_time = st.slider("Utility On-time Rate", 0.0, 1.0, 0.85, step=0.01)
            util_months = st.slider("Months of Utility History", 0, 72, 24)

        has_mobile = st.checkbox("I have mobile money data", value=True)
        if has_mobile:
            mobile_vol = st.slider("Mobile Money Volume (VND/mo)", 0, 100_000_000, 20_000_000, step=1_000_000, format="%d")
            mobile_consistency = st.slider("Mobile Consistency Score", 0.0, 1.0, 0.75, step=0.01)

        st.divider()
        run_btn = st.button("🚀 Run Credit Assessment", type="primary", use_container_width=True)


# ── Main content ───────────────────────────────────────────────────────────────
st.markdown("# 🏦 CreditAgent — AI Credit Assessment Dashboard")
st.markdown("*Multi-agent system for SME credit evaluation including thin-file applicants*")

if "result" not in st.session_state:
    st.session_state.result = None

if run_btn:
    with st.spinner("Running agent pipeline..."):
        if input_mode == "Demo Personas":
            result = run_assessment(selected_id)
        else:
            payload = {
                "name": user_name,
                "has_bank_account": has_bank,
                "profile": {
                    "gender": gender,
                    "age_group": age_group,
                    "region": region,
                    "employment_type": employment,
                },
            }
            if has_bank:
                payload["bank_data"] = {
                    "monthly_income": monthly_income,
                    "dti": dti,
                    "on_time_rate": on_time_rate,
                    "loan_amnt": loan_amnt,
                    "revol_util": revol_util,
                    "int_rate": int_rate,
                    "open_acc": open_acc,
                    "pub_rec": pub_rec,
                    "delinq_2yrs": delinq,
                    "inq_last_6mths": inq_6m,
                    "mort_acc": mort_acc,
                }
            if has_utility:
                payload["utility_data"] = {
                    "on_time_rate": util_on_time,
                    "months_history": util_months,
                }
            if has_mobile:
                payload["mobile_data"] = {
                    "monthly_volume": mobile_vol,
                    "consistency_score": mobile_consistency,
                }

            result = run_custom_assessment(payload)

        if result:
            st.session_state.result = result

result = st.session_state.result

if result is None:
    # Welcome screen
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size:40px">🤖</div>
            <h3>6 AI Agents</h3>
            <p>Parallel specialist agents evaluate financial, alternative, and behavioral signals</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size:40px">⚡</div>
            <h3>Thin-file Ready</h3>
            <p>Approve SMEs with no bank history using utility bills & mobile money data</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size:40px">⚖️</div>
            <h3>Fairness Built-in</h3>
            <p>Disparate impact, counterfactual fairness checks on every decision</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("Select a borrower persona or enter custom data from the sidebar, then click **Run Credit Assessment**")
else:
    # ── Thin-file banner ──────────────────────────────────────────────────────
    if result.get("is_underbanked") and result.get("decision") in ("APPROVE", "ESCALATE"):
        st.markdown("""
        <div class="thin-file-banner">
            ⚡ THIN-FILE APPLICANT — Decision powered by <strong>Alternative Data</strong>
            (Utility payments + Mobile money) — No bank account required!
        </div>
        """, unsafe_allow_html=True)

    # ── Top metrics row ───────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns([2, 2, 2, 1])

    with col1:
        score = result["composite_score"]
        color = get_score_color(score)
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">COMPOSITE SCORE</div>
            <div class="score-display">{score}</div>
            <div style="color:{color}; font-weight:600">{result["risk_tier"]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(get_decision_badge(result["decision"]), unsafe_allow_html=True)
        if result["decision"] == "APPROVE":
            limit_m = result["credit_limit"] / 1_000_000
            st.markdown(f"""
            <div class="credit-limit-info">
                Up to <b>{limit_m:.0f}M VND</b> @ {result["interest_rate_range"]}
            </div>
            """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">FINANCIAL SCORE</div>
            <div class="score-value-financial">{result["financial_score"]}</div>
            <div class="label">ALTERNATIVE SCORE</div>
            <div class="score-value-alternative">{result["alternative_score"]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.metric("⏱️ Time", f"{result['processing_time_ms']}ms")
        st.metric("📊 Completeness", f"{result['data_completeness']:.0%}")
        bias_icon = "🔴" if result['bias_detected'] else "🟢"
        st.metric("⚖️ Bias", f"{bias_icon}")

    st.divider()

    # ── Borrower info ─────────────────────────────────────────────────────────
    st.markdown(f"**Borrower:** {result.get('borrower_name', 'N/A')} | **Scenario:** {result.get('scenario', 'N/A')}")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Score Breakdown",
        "🤖 Agent Pipeline",
        "📄 Full Report",
        "⚖️ Fairness Metrics",
    ])

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(score_gauge(result["composite_score"], "Composite Score"), use_container_width=True)
        with col_b:
            breakdown = result.get("score_breakdown", {})
            fig_break = go.Figure(go.Bar(
                x=["Financial", "Alternative", "Behavioral"],
                y=[
                    breakdown.get("financial_score", result["financial_score"]),
                    breakdown.get("alternative_score", result["alternative_score"]),
                    breakdown.get("behavioral_score", 500),
                ],
                marker_color=["#60a5fa", "#a78bfa", "#34d399"],
                text=[
                    f'{breakdown.get("financial_score", result["financial_score"])}',
                    f'{breakdown.get("alternative_score", result["alternative_score"])}',
                    f'{breakdown.get("behavioral_score", 500)}',
                ],
                textposition="outside",
            ))
            fig_break.update_layout(
                title={"text": "Component Scores (0-1000)"},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=200,
                margin=dict(l=10, r=10, t=50, b=10),
                yaxis={"range": [0, 1050], "gridcolor": "#334155"},
                showlegend=False,
            )
            st.plotly_chart(fig_break, use_container_width=True)

        shap_fig = shap_chart(result.get("shap_summary", {}), list(result.get("shap_summary", {}).keys()))
        if shap_fig:
            st.plotly_chart(shap_fig, use_container_width=True)

        col_s, col_c = st.columns(2)
        with col_s:
            st.markdown("### ✅ Key Strengths")
            for s in result.get("key_strengths", []):
                st.success(s)
        with col_c:
            st.markdown("### ⚠️ Key Concerns")
            for c in result.get("key_concerns", []):
                st.warning(c)

    with tab2:
        st.markdown("### 🤖 Agent Execution Pipeline")
        pipeline = result.get("agent_pipeline", [])
        for i, step in enumerate(pipeline):
            css = f"agent-{step.get('status', 'done')}"
            icon = {"done": "✅", "override": "🔄", "running": "⏳"}.get(step.get("status"), "✅")
            st.markdown(f"""
            <div class="agent-step {css}">
                <b>{icon} Step {i+1}: {step.get("agent", "")}</b>
                <span style="float:right; font-size:12px">{step.get("status", "").upper()}</span><br>
                <span>{step.get("output", "")}</span>
            </div>
            """, unsafe_allow_html=True)

        st.divider()
        st.markdown("### 📡 Alternative Data Signals")
        signals = result.get("alternative_signals", {})
        if signals:
            cols = st.columns(min(len(signals), 5))
            for i, (k, v) in enumerate(signals.items()):
                with cols[i % len(cols)]:
                    if isinstance(v, float):
                        st.metric(k.replace("_", " ").title(), f"{v:.2f}")
                    else:
                        st.metric(k.replace("_", " ").title(), f"{v:,}")

    with tab3:
        st.markdown("### 📄 AI-Generated Credit Assessment Report")
        if result.get("is_underbanked"):
            st.info("⚡ This report was generated for a **thin-file** applicant evaluated primarily on alternative data.")

        report_text = result.get("report", "No report generated.")
        st.markdown(f"""<div class="report-box">{report_text}</div>""", unsafe_allow_html=True)

        reasoning = result.get("reasoning", "")
        if reasoning:
            with st.expander("🧠 Agent Reasoning"):
                st.markdown(reasoning)

    with tab4:
        st.markdown("### ⚖️ Fairness & Bias Analysis")

        if result.get("bias_detected"):
            st.error("🔴 **BIAS DETECTED** — Decision has been reviewed for potential fairness issues")
        else:
            st.success("🟢 **FAIRNESS PASS** — No significant bias detected across protected attributes")

        metrics = result.get("fairness_metrics", {})

        fairness_rows = []
        metric_map = {
            "gender_disparate_impact": ("Gender Disparate Impact", "≥ 0.80", 0.80, True),
            "gender_statistical_parity": ("Gender Statistical Parity", "≤ 0.10", 0.10, False),
            "regional_disparate_impact": ("Regional Disparate Impact", "≥ 0.80", 0.80, True),
        }

        for key, (label, threshold, thresh_val, higher_better) in metric_map.items():
            if key in metrics:
                val = metrics[key]
                if higher_better:
                    status = "✅ Pass" if val >= thresh_val else "❌ Fail"
                else:
                    status = "✅ Pass" if val <= thresh_val else "❌ Fail"
                fairness_rows.append({"Metric": label, "Value": f"{val:.3f}", "Threshold": threshold, "Status": status})

        if fairness_rows:
            import pandas as pd
            df = pd.DataFrame(fairness_rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

        cf = metrics.get("counterfactual_fairness", {})
        if cf:
            st.markdown("#### 🔄 Counterfactual Fairness (Gender Flip Test)")
            col1, col2, col3 = st.columns(3)
            col1.metric("Original Score", cf.get("original_score", "N/A"))
            col2.metric("Counterfactual Score", cf.get("counterfactual_score", "N/A"))
            col3.metric("Score Change", f"{cf.get('score_change_pct', 0):.1f}%", help="Threshold: ≤ 5%")

        bias_flags = metrics.get("bias_flags", [])
        if bias_flags:
            st.error(f"🚩 Bias flags triggered: {', '.join(bias_flags)}")
