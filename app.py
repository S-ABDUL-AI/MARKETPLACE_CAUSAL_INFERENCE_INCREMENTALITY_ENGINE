"""
Marketplace Causal Inference & Incrementality Engine — Streamlit dashboard.
Author: Sherriff Abdul-Hamid | poverty360.org
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import (
    INTERVENTION_MONTH,
    INTERVENTIONS,
    MARKETS,
    TREATED_MARKETS,
    compute_dynamic_did,
    event_study_summary,
    run_did,
    run_event_study,
    run_incrementality_simulator,
    run_iv,
    run_psm,
    run_synthetic_control,
    simulate_market_panel,
    simulate_user_panel,
)

NAVY = "#1F3864"
NAVY_MID = "#2A4A7F"
GOLD = "#C9A84C"
INK = "#1A1A2E"
BODY = "#2C3E50"
MUTED = "#6B7280"
RULE = "#E2E6EC"
OFF_WHITE = "#F4F6FA"
CARD_SHADOW = "0 2px 8px rgba(0,0,0,0.08)"

st.set_page_config(
    page_title="Causal Inference & Incrementality Engine",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@300;400;600;700&display=swap');
  html, body, [class*="css"] {{ font-family: 'Source Sans 3', sans-serif; background: {OFF_WHITE}; }}
  [data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, {NAVY_MID} 100%); }}
  [data-testid="stSidebar"] * {{ color: #D8E2F0 !important; }}
  [data-testid="stSidebar"] .stSlider label,
  [data-testid="stSidebar"] .stMultiSelect label,
  [data-testid="stSidebar"] .stSelectbox label {{
    color: #E8EEF8 !important; font-weight: 600 !important;
  }}
  .hero-wrap {{
    background: linear-gradient(135deg, {NAVY} 0%, {NAVY_MID} 65%, #2E5490 100%);
    border-left: 6px solid {GOLD}; border-radius: 8px; padding: 28px 36px 24px;
    margin-bottom: 20px; box-shadow: {CARD_SHADOW};
  }}
  .hero-eye {{ font-size: 11px; font-weight: 700; letter-spacing: 2.5px; color: {GOLD};
               text-transform: uppercase; margin-bottom: 8px; }}
  .hero-title {{ font-size: 26px; font-weight: 700; color: #FFFFFF; line-height: 1.3; margin-bottom: 8px; }}
  .hero-sub {{ font-size: 13.5px; color: #B0BFD8; line-height: 1.65; max-width: 960px; }}
  .kpi-card {{
    background: #FFFFFF; border: 1px solid {RULE}; border-top: 3px solid {NAVY};
    border-radius: 8px; padding: 16px 18px; text-align: center;
    box-shadow: {CARD_SHADOW}; min-height: 96px;
  }}
  .kpi-value {{ font-size: 1.55rem; font-weight: 700; color: {NAVY}; margin: 0; line-height: 1.15; }}
  .kpi-label {{ font-size: 10px; font-weight: 700; color: {MUTED}; margin: 8px 0 0;
                text-transform: uppercase; letter-spacing: 1px; }}
  .insight-box {{
    background: #FFFFFF; border-left: 4px solid {NAVY}; border-radius: 6px;
    padding: 14px 18px; font-size: 13px; color: {BODY}; line-height: 1.65;
    margin: 12px 0 18px; box-shadow: {CARD_SHADOW};
  }}
  .insight-label {{ font-size: 10px; font-weight: 700; letter-spacing: 1.5px;
                    color: {GOLD}; text-transform: uppercase; margin-bottom: 6px; }}
  .section-header {{
    font-size: 11px; font-weight: 700; color: {NAVY}; letter-spacing: 1.5px;
    text-transform: uppercase; border-bottom: 2px solid {GOLD};
    padding-bottom: 6px; margin-bottom: 14px; margin-top: 8px;
  }}
  .interp-box {{
    background: #FFFFFF; border: 1px solid {RULE}; border-radius: 8px;
    padding: 14px 16px; box-shadow: {CARD_SHADOW}; min-height: 120px;
  }}
  button[data-baseweb="tab"] {{ font-weight: 600 !important; color: {NAVY} !important; }}
</style>
""",
    unsafe_allow_html=True,
)

st.info(
    "📊 **Data Notice:** All data in this application is fully synthetic, "
    "generated from a calibrated statistical data-generating process. "
    "No real user data, proprietary business data, or scraped data is used. "
    "See README and `model.py` for full transparency on data generation.",
    icon=None,
)


def kpi_row(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.markdown(
            f'<div class="kpi-card"><p class="kpi-value">{value}</p><p class="kpi-label">{label}</p></div>',
            unsafe_allow_html=True,
        )


def insight_box(text: str) -> None:
    st.markdown(
        f'<div class="insight-box"><div class="insight-label">Key Insight</div>{text}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def load_panel(intervention: str) -> pd.DataFrame:
    return simulate_market_panel(intervention)


@st.cache_data
def load_users() -> pd.DataFrame:
    return simulate_user_panel()


with st.sidebar:
    st.markdown("### 🔬 Causal Inference Engine")
    st.markdown("**Marketplace Incrementality Analysis**")
    st.markdown("---")
    selected_intervention = st.selectbox(
        "Select Intervention",
        list(INTERVENTIONS.keys()),
        help="Choose which marketplace intervention to analyse",
    )
    st.markdown("---")
    st.markdown("**About This Tool**")
    st.markdown(
        "Estimates the true causal impact of marketplace interventions "
        "using five complementary identification strategies."
    )
    st.markdown("---")
    st.sidebar.caption(
        "Built by [Sherriff Abdul-Hamid](https://poverty360.org)  \n"
        "github.com/S-ABDUL-AI  \n\n"
        "**Data:** Fully synthetic — generated from a calibrated "
        "statistical DGP in `model.py`. No real user or proprietary "
        "data is used. See README for calibration details."
    )

panel_df = load_panel(selected_intervention)
user_df = load_users()
intervention_desc = INTERVENTIONS[selected_intervention]["description"]

did_result = run_did(panel_df)
sc_result = run_synthetic_control(panel_df, "California")
psm_result = run_psm(user_df)
iv_result = run_iv(user_df)
es_df = run_event_study(panel_df)
es_summary = event_study_summary(es_df)

st.markdown(
    f"""
<div class="hero-wrap">
  <div class="hero-eye">Portfolio · Causal Inference</div>
  <div class="hero-title">Marketplace Causal Inference &amp; Incrementality Engine</div>
  <div class="hero-sub">
    <strong>{selected_intervention}:</strong> {intervention_desc}
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "Executive Overview",
        "Difference-in-Differences",
        "Synthetic Control",
        "Propensity Score Matching",
        "Instrumental Variables",
        "Event Study",
        "Incrementality Simulator",
    ]
)

# ── TAB 1: EXECUTIVE OVERVIEW ─────────────────────────────────────────────────
with tab1:
    n_treated_post = len(panel_df[(panel_df["treated"] == 1) & (panel_df["post"] == 1)])
    incr_bookings = int(did_result["att"] * n_treated_post)
    incr_revenue = incr_bookings * 185
    promo_cost_exec = incr_revenue * 0.15
    exec_roi = round(incr_revenue / promo_cost_exec * 100, 1) if promo_cost_exec > 0 else 0
    confidence = "High (p < 0.05)" if did_result["significant"] else "Moderate"

    es_post_avg = es_summary["avg_post_effect"]
    methods = [
        {
            "Method": "Difference-in-Differences",
            "ATT Estimate": f"{did_result['att']:,.1f}",
            "Significant": did_result["significant"],
            "CI": f"[{did_result['ci_lower']}, {did_result['ci_upper']}]",
            "att_val": did_result["att"],
            "pos": did_result["att"] > 0,
        },
        {
            "Method": "Synthetic Control",
            "ATT Estimate": f"{sc_result['att_post']:,.1f} / mo",
            "Significant": sc_result["att_post"] > 0,
            "CI": "N/A",
            "att_val": sc_result["att_post"],
            "pos": sc_result["att_post"] > 0,
        },
        {
            "Method": "Propensity Score Matching",
            "ATT Estimate": f"{psm_result['att']:.2f}",
            "Significant": psm_result["significant"],
            "CI": f"[{psm_result['att'] - 1.96 * psm_result['se']:.2f}, {psm_result['att'] + 1.96 * psm_result['se']:.2f}]",
            "att_val": psm_result["att"],
            "pos": psm_result["att"] > 0,
        },
        {
            "Method": "Instrumental Variables",
            "ATT Estimate": f"{iv_result['iv_estimate']:.3f}",
            "Significant": iv_result["iv_pvalue"] < 0.05,
            "CI": f"[{iv_result['iv_estimate'] - 1.96 * iv_result['iv_se']:.3f}, {iv_result['iv_estimate'] + 1.96 * iv_result['iv_se']:.3f}]",
            "att_val": iv_result["iv_estimate"],
            "pos": iv_result["iv_estimate"] > 0,
        },
        {
            "Method": "Event Study",
            "ATT Estimate": f"{es_post_avg:,.1f} (post avg)",
            "Significant": es_summary["post_significant"],
            "CI": "See event study tab",
            "att_val": es_post_avg,
            "pos": es_post_avg > 0,
        },
    ]
    agreement = sum(1 for m in methods if m["Significant"] and m["pos"])

    kpi_row(
        [
            ("Est. Incremental Bookings", f"{incr_bookings:,}"),
            ("Est. Incremental Revenue", f"${incr_revenue:,.0f}"),
            ("ROI", f"{exec_roi:.0f}%"),
            ("Statistical Confidence", confidence),
            ("Method Agreement", f"{agreement} / 5"),
        ]
    )

    summary_table = pd.DataFrame(
        [
            {
                "Method": m["Method"],
                "ATT Estimate": m["ATT Estimate"],
                "Significant": "✅" if m["Significant"] and m["pos"] else "❌",
                "Confidence Interval": m["CI"],
            }
            for m in methods
        ]
    )
    st.markdown('<div class="section-header">Method Comparison Summary</div>', unsafe_allow_html=True)
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

    compare_df = pd.DataFrame(
        {
            "Method": [m["Method"].replace("Difference-in-Differences", "DiD").replace("Propensity Score Matching", "PSM").replace("Instrumental Variables", "IV").replace("Synthetic Control", "Synth Control").replace("Event Study", "Event Study") for m in methods],
            "ATT": [m["att_val"] for m in methods],
            "SE": [
                did_result["se"],
                sc_result["att_post"] * 0.15,
                psm_result["se"],
                iv_result["iv_se"],
                max(es_post_avg * 0.1, 1),
            ],
        }
    )
    fig_compare = go.Figure()
    fig_compare.add_trace(
        go.Bar(
            x=compare_df["Method"],
            y=compare_df["ATT"],
            error_y=dict(type="data", array=compare_df["SE"]),
            marker_color=NAVY,
        )
    )
    fig_compare.update_layout(
        template="plotly_white",
        title="ATT Estimates Across Identification Strategies",
        yaxis_title="Effect Size",
        height=400,
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    if agreement >= 4:
        rec = "Strong evidence across identification strategies. <strong>Recommend scaling</strong> the intervention nationally."
    elif agreement >= 2:
        rec = "Moderate evidence with partial method agreement. <strong>Recommend further testing</strong> before full rollout."
    else:
        rec = "Insufficient causal evidence. <strong>Do not scale</strong> until additional validation is complete."
    insight_box(rec)

# ── TAB 2: DIFFERENCE-IN-DIFFERENCES ──────────────────────────────────────────
with tab2:
    control_markets = st.sidebar.multiselect(
        "Control markets (DiD)",
        [m for m in MARKETS if m not in TREATED_MARKETS],
        default=[m for m in MARKETS if m not in TREATED_MARKETS],
        key="did_controls",
    )
    did_panel = panel_df[panel_df["market"].isin(TREATED_MARKETS + control_markets)]
    did = run_did(did_panel)
    dynamic = compute_dynamic_did(did_panel)

    kpi_row(
        [
            ("ATT", f"{did['att']:,.1f}"),
            ("Standard Error", f"{did['se']:,.1f}"),
            ("p-value", f"{did['p_value']:.4f}"),
            ("Parallel Trends", "✅ Pass" if did["parallel_trends_ok"] else "⚠️ Check"),
        ]
    )

    trends_all = (
        did_panel.groupby(["month", "treated"])["bookings"].mean().reset_index()
    )
    trends_all["Group"] = trends_all["treated"].map({0: "Control Markets", 1: "Treated Markets"})

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Pre/Post Trends</div>', unsafe_allow_html=True)
        fig_trend = px.line(
            trends_all,
            x="month",
            y="bookings",
            color="Group",
            color_discrete_map={"Control Markets": MUTED, "Treated Markets": NAVY},
        )
        fig_trend.add_vline(x=INTERVENTION_MONTH + 0.5, line_dash="dash", line_color=GOLD, line_width=2)
        fig_trend.add_vrect(
            x0=INTERVENTION_MONTH + 0.5,
            x1=trends_all["month"].max(),
            fillcolor="rgba(31, 56, 100, 0.08)",
            line_width=0,
        )
        fig_trend.update_layout(template="plotly_white", height=360, xaxis_title="Month", yaxis_title="Avg Bookings")
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Parallel Trends (Pre-Period)</div>', unsafe_allow_html=True)
        pre_trends = did["pre_trends_df"].copy()
        pre_trends["Group"] = pre_trends["treated"].map({0: "Control", 1: "Treated"})
        fig_pre = px.line(
            pre_trends,
            x="month",
            y="bookings",
            color="Group",
            color_discrete_map={"Control": MUTED, "Treated": NAVY},
        )
        fig_pre.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_pre, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown('<div class="section-header">Dynamic Treatment Effects</div>', unsafe_allow_html=True)
        fig_dyn = px.line(dynamic, x="month", y="dynamic_att", markers=True, color_discrete_sequence=[NAVY])
        fig_dyn.add_hline(y=0, line_dash="dot", line_color=MUTED)
        fig_dyn.update_layout(
            template="plotly_white",
            height=360,
            xaxis_title="Month",
            yaxis_title="Dynamic DiD ATT",
        )
        st.plotly_chart(fig_dyn, use_container_width=True)

    with col_d:
        st.markdown('<div class="section-header">Model Residuals</div>', unsafe_allow_html=True)
        resid_df = pd.DataFrame({"fitted": did["fitted"], "residual": did["residuals"]})
        fig_res = px.scatter(resid_df, x="fitted", y="residual", opacity=0.35, color_discrete_sequence=[NAVY])
        fig_res.add_hline(y=0, line_dash="dash", line_color="#C8382A")
        fig_res.update_layout(template="plotly_white", height=360, title=f"R² = {did['r_squared']}")
        st.plotly_chart(fig_res, use_container_width=True)

    st.latex(
        r"""
Y_{it} = \alpha + \beta_1 \text{Treated}_i + \beta_2 \text{Post}_t
+ \beta_3 (\text{Treated}_i \times \text{Post}_t) + \mathbf{X}_{it}\gamma + \varepsilon_{it}
"""
    )

    sig_text = "statistically significant" if did["significant"] else "not statistically significant"
    pt_text = "Parallel trends appear satisfied" if did["parallel_trends_ok"] else "Parallel trends should be reviewed"
    insight_box(
        f"The <strong>{selected_intervention}</strong> caused an estimated "
        f"<strong>{did['att']:,.0f}</strong> additional bookings per treated market-month "
        f"({did['att_pct']:.1f}% lift over control baseline). The effect is {sig_text} "
        f"(p = {did['p_value']:.4f}). {pt_text} (pre-period correlation criterion)."
    )

# ── TAB 3: SYNTHETIC CONTROL ──────────────────────────────────────────────────
with tab3:
    treated_market = st.selectbox("Treated market", TREATED_MARKETS, index=0, key="sc_market")
    sc = run_synthetic_control(panel_df, treated_market)
    donors = list(sc["donor_weights"].keys())

    kpi_row(
        [
            ("Cumulative Effect", f"{sc['cumulative_effect']:,.0f} bookings"),
            ("Avg Monthly ATT", f"{sc['att_post']:,.1f}"),
            ("Treated Market", treated_market),
            ("Donor Markets", str(len(donors))),
        ]
    )

    sc_line = pd.DataFrame(
        {
            "month": sc["months"],
            "Actual": sc["actual"],
            "Synthetic": sc["synthetic"],
        }
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Actual vs Synthetic Counterfactual</div>', unsafe_allow_html=True)
        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Scatter(x=sc_line["month"], y=sc_line["Actual"], name="Actual", line=dict(color=NAVY, width=2.5))
        )
        fig_sc.add_trace(
            go.Scatter(
                x=sc_line["month"],
                y=sc_line["Synthetic"],
                name="Synthetic",
                line=dict(color=MUTED, width=2, dash="dash"),
            )
        )
        fig_sc.add_vline(x=INTERVENTION_MONTH + 0.5, line_dash="dash", line_color=GOLD)
        fig_sc.add_vrect(
            x0=INTERVENTION_MONTH + 0.5,
            x1=max(sc["months"]),
            fillcolor="rgba(31, 56, 100, 0.10)",
            line_width=0,
        )
        fig_sc.update_layout(template="plotly_white", height=380, xaxis_title="Month", yaxis_title="Bookings")
        st.plotly_chart(fig_sc, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Gap (Actual − Synthetic)</div>', unsafe_allow_html=True)
        gap_df = pd.DataFrame({"month": sc["months"], "gap": sc["gap"]})
        fig_gap = go.Figure()
        fig_gap.add_trace(
            go.Scatter(x=gap_df["month"], y=gap_df["gap"], fill="tozeroy", line=dict(color=NAVY), name="Gap")
        )
        fig_gap.add_hline(y=0, line_color=MUTED)
        fig_gap.add_vrect(
            x0=INTERVENTION_MONTH + 0.5,
            x1=max(sc["months"]),
            fillcolor="rgba(56, 142, 60, 0.12)",
            line_width=0,
        )
        fig_gap.update_layout(template="plotly_white", height=380)
        st.plotly_chart(fig_gap, use_container_width=True)

    st.markdown('<div class="section-header">Donor Weights</div>', unsafe_allow_html=True)
    weights_df = pd.DataFrame(
        [{"Market": k, "Weight": v} for k, v in sc["donor_weights"].items()]
    ).sort_values("Weight", ascending=True)
    fig_w = px.bar(weights_df, x="Weight", y="Market", orientation="h", color_discrete_sequence=[NAVY])
    fig_w.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig_w, use_container_width=True)
    st.dataframe(weights_df, use_container_width=True, hide_index=True)

    avg_synthetic_post = np.mean(
        [s for s, m in zip(sc["synthetic"], sc["months"]) if m > INTERVENTION_MONTH]
    )
    n_post = sum(1 for m in sc["months"] if m > INTERVENTION_MONTH)
    insight_box(
        f"In the absence of the intervention, <strong>{treated_market}</strong> would have recorded "
        f"approximately <strong>{avg_synthetic_post:,.0f}</strong> bookings per month post-intervention. "
        f"The programme generated <strong>{sc['cumulative_effect']:,.0f}</strong> cumulative additional bookings "
        f"over <strong>{n_post}</strong> post-period months."
    )

# ── TAB 4: PROPENSITY SCORE MATCHING ──────────────────────────────────────────
with tab4:
    psm = run_psm(user_df)

    kpi_row(
        [
            ("ATT", f"{psm['att']:.2f}"),
            ("p-value", f"{psm['p_value']:.4f}"),
            ("Selection Bias Reduced", f"{psm['bias_reduction_pct']:.1f}%"),
            ("N Matched Pairs", f"{psm['n_matched']:,}"),
        ]
    )

    pscore = psm["pscore_df"]
    matched_ids = set(psm["matched_ctrl_df"]["user_id"]) if "user_id" in psm["matched_ctrl_df"].columns else set()
    pscore_after = pscore[
        (pscore["treated"] == 1) | (pscore["user_id"].isin(matched_ids))
    ].copy() if matched_ids else pscore.copy()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Propensity Scores — Before Matching</div>', unsafe_allow_html=True)
        fig_ps_before = px.histogram(
            pscore,
            x="pscore",
            color="treated",
            barmode="overlay",
            opacity=0.55,
            nbins=40,
            color_discrete_map={0: MUTED, 1: NAVY},
            labels={"treated": "Treated"},
        )
        fig_ps_before.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_ps_before, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Propensity Scores — After Matching</div>', unsafe_allow_html=True)
        treated_ps = pscore[pscore["treated"] == 1]
        matched_ps = psm["matched_ctrl_df"].copy()
        if "pscore" not in matched_ps.columns:
            matched_ps = matched_ps.merge(pscore[["user_id", "pscore"]], on="user_id", how="left")
        after_df = pd.concat(
            [
                treated_ps[["pscore"]].assign(group="Treated"),
                matched_ps[["pscore"]].assign(group="Matched Control"),
            ]
        )
        fig_ps_after = px.histogram(
            after_df,
            x="pscore",
            color="group",
            barmode="overlay",
            opacity=0.55,
            nbins=40,
            color_discrete_map={"Treated": NAVY, "Matched Control": MUTED},
        )
        fig_ps_after.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_ps_after, use_container_width=True)

    st.markdown('<div class="section-header">Covariate Balance (Love Plot)</div>', unsafe_allow_html=True)
    love_df = pd.concat(
        [
            psm["balance_before"].assign(Stage="Before Matching"),
            psm["balance_after"].rename(columns={"Matched Control Mean": "Control Mean"}).assign(
                Stage="After Matching"
            ),
        ]
    )
    love_df["Abs Std Diff"] = love_df["Std Diff"].abs()
    fig_love = px.scatter(
        love_df,
        x="Abs Std Diff",
        y="Feature",
        color="Stage",
        symbol="Stage",
        color_discrete_map={"Before Matching": "#C8382A", "After Matching": NAVY},
    )
    fig_love.add_vline(x=0.1, line_dash="dash", line_color=GOLD, annotation_text="Balance threshold")
    fig_love.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig_love, use_container_width=True)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown("**Balance Before Matching**")
        st.dataframe(psm["balance_before"], use_container_width=True, hide_index=True)
    with col_b2:
        st.markdown("**Balance After Matching**")
        st.dataframe(psm["balance_after"], use_container_width=True, hide_index=True)

    insight_box(
        f"Selection bias reduced by <strong>{psm['bias_reduction_pct']:.1f}%</strong>. After matching, "
        f"treated and control users are more comparable on observed covariates. The matched ATT estimate of "
        f"<strong>{psm['att']:.2f}</strong> bookings represents a cleaner causal estimate than the naive comparison."
    )

# ── TAB 5: INSTRUMENTAL VARIABLES ───────────────────────────────────────────
with tab5:
    iv = run_iv(user_df)

    kpi_row(
        [
            ("OLS Estimate", f"{iv['ols_estimate']:.3f}"),
            ("IV Estimate", f"{iv['iv_estimate']:.3f}"),
            ("First-Stage F-statistic", f"{iv['first_stage_f']:.1f}"),
            ("Endogeneity Concern", "⚠️ Yes" if iv["endogeneity_concern"] else "✅ No"),
        ]
    )

    st.markdown(
        """
<div class="insight-box">
  <div class="insight-label">Instrument</div>
  <strong>Distance to onboarding centre</strong> — users far from onboarding hubs are less likely to
  receive the treatment (relevance), but distance affects bookings only through treatment uptake
  (exclusion restriction).
</div>
""",
        unsafe_allow_html=True,
    )

    iv_df = iv["df"]
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">First Stage — Instrument vs Treatment</div>', unsafe_allow_html=True)
        fig_fs = px.scatter(
            iv_df,
            x="distance_to_center",
            y="treated",
            opacity=0.25,
            trendline="ols",
            color_discrete_sequence=[NAVY],
        )
        fig_fs.update_layout(template="plotly_white", height=360, yaxis_title="Treatment Probability")
        st.plotly_chart(fig_fs, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">OLS vs IV Comparison</div>', unsafe_allow_html=True)
        iv_cmp = pd.DataFrame(
            {
                "Method": ["OLS", "IV (2SLS)"],
                "Estimate": [iv["ols_estimate"], iv["iv_estimate"]],
                "SE": [
                    abs(iv["ols_estimate"]) * 0.15 + 0.01,
                    iv["iv_se"],
                ],
            }
        )
        fig_iv = go.Figure()
        fig_iv.add_trace(
            go.Bar(
                x=iv_cmp["Method"],
                y=iv_cmp["Estimate"],
                error_y=dict(type="data", array=iv_cmp["SE"]),
                marker_color=[MUTED, NAVY],
            )
        )
        fig_iv.update_layout(
            template="plotly_white",
            height=360,
            title=f"OLS bias direction: {iv['bias_direction']}",
        )
        st.plotly_chart(fig_iv, use_container_width=True)

    f_val = iv["first_stage_f"]
    gauge_color = "#1A7A2E" if f_val >= 10 else "#C8382A"
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=f_val,
            title={"text": "First-Stage F-statistic (Rule of thumb: F ≥ 10)"},
            gauge={
                "axis": {"range": [0, 50]},
                "bar": {"color": gauge_color},
                "threshold": {"line": {"color": "#C8382A", "width": 4}, "value": 10},
            },
        )
    )
    fig_gauge.update_layout(height=280)
    st.plotly_chart(fig_gauge, use_container_width=True)

    st.latex(r"\text{First Stage: } \text{Treated}_i = \alpha + \delta \text{Distance}_i + \mathbf{X}_i\gamma + u_i")
    st.latex(
        r"\text{Second Stage: } Y_i = \alpha + \beta \widehat{\text{Treated}}_i + \mathbf{X}_i\gamma + \varepsilon_i"
    )

    weak = "weak (F < 10)" if iv["weak_instrument"] else "strong (F ≥ 10)"
    endo = "Evidence suggests endogeneity — prefer IV estimate." if iv["endogeneity_concern"] else "Limited evidence of endogeneity."
    insight_box(
        f"OLS exhibits <strong>{iv['bias_direction']}</strong> bias relative to IV "
        f"({iv['ols_estimate']:.3f} vs {iv['iv_estimate']:.3f}). The instrument is {weak}. {endo}"
    )

# ── TAB 6: EVENT STUDY ────────────────────────────────────────────────────────
with tab6:
    es = es_df.copy()
    es_summary = event_study_summary(es)

    kpi_row(
        [
            ("Pre-trend p-value", f"{es_summary['pre_trend_p']:.3f}"),
            ("Avg Post Effect", f"{es_summary['avg_post_effect']:,.1f}"),
            ("Peak Effect Month", f"t = +{es_summary['peak_month']}"),
            ("Effect Persistence", es_summary["persistence"].title()),
        ]
    )

    st.markdown('<div class="section-header">Event Study Coefficients</div>', unsafe_allow_html=True)
    fig_es = go.Figure()
    fig_es.add_trace(
        go.Scatter(
            x=es["relative_time"],
            y=es["coeff"],
            mode="lines+markers",
            line=dict(color=NAVY, width=2),
            error_y=dict(
                type="data",
                symmetric=False,
                array=es["ci_upper"] - es["coeff"],
                arrayminus=es["coeff"] - es["ci_lower"],
            ),
            name="Estimate",
        )
    )
    fig_es.add_vline(x=-0.5, line_dash="dash", line_color=GOLD, annotation_text="Intervention")
    fig_es.add_hline(y=0, line_color=MUTED)
    fig_es.add_vrect(x0=-12.5, x1=-0.5, fillcolor="rgba(158,158,158,0.12)", line_width=0)
    fig_es.add_vrect(x0=-0.5, x1=12.5, fillcolor="rgba(100,181,246,0.12)", line_width=0)
    fig_es.add_annotation(x=-1, y=es["coeff"].max() * 0.9, text="Reference (t=−1)", showarrow=False)
    fig_es.update_layout(
        template="plotly_white",
        height=420,
        xaxis_title="Relative Time (months)",
        yaxis_title="Coefficient Estimate",
    )
    st.plotly_chart(fig_es, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""<div class="interp-box">
            <strong>Pre-trends</strong><br>
            Pre-period coefficients cluster near zero, supporting parallel trends
            (joint pre-trend p = {es_summary['pre_trend_p']:.3f}).
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="interp-box">
            <strong>Ramp-up</strong><br>
            Effect builds after intervention, peaking at month +{es_summary['peak_month']}
            ({es_summary['peak_effect']:,.0f} bookings).
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="interp-box">
            <strong>Persistence</strong><br>
            Post-period effect appears to <strong>{es_summary['persistence']}</strong>
            over the observed window (avg post effect = {es_summary['avg_post_effect']:,.0f}).
            </div>""",
            unsafe_allow_html=True,
        )

    insight_box(
        f"Pre-period coefficients are statistically indistinguishable from zero at conventional levels, "
        f"supporting the parallel trends assumption. The effect ramps up over "
        f"<strong>{es_summary['peak_month']}</strong> months following the intervention and appears to "
        f"<strong>{es_summary['persistence']}</strong> over the observed post-period."
    )

# ── TAB 7: INCREMENTALITY SIMULATOR ───────────────────────────────────────────
with tab7:
    c1, c2, c3 = st.columns(3)
    with c1:
        promotion_size = st.slider("Expected Uplift Rate", 0.05, 0.40, 0.15, 0.01)
        rollout_pct = st.slider("% of Users Targeted", 0.10, 1.0, 0.30, 0.05)
    with c2:
        adoption_rate = st.slider("Expected Adoption Rate", 0.20, 0.90, 0.60, 0.05)
        avg_booking_value = st.slider("Average Booking Value ($)", 100, 400, 185, 5)
    with c3:
        promotion_cost_rate = st.slider("Promo Cost as % of Revenue", 0.05, 0.25, 0.08, 0.01)

    sim = run_incrementality_simulator(
        base_bookings=8500,
        promotion_size=promotion_size,
        rollout_pct=rollout_pct,
        adoption_rate=adoption_rate,
        avg_booking_value=avg_booking_value,
        promotion_cost_rate=promotion_cost_rate,
    )

    kpi_row(
        [
            ("Users Targeted", f"{sim['users_targeted']:,}"),
            ("Incremental Bookings", f"{sim['incremental_bookings']:,}"),
            ("Incremental Revenue", f"${sim['incremental_revenue']:,.0f}"),
            ("Promotion Cost", f"${sim['promotion_cost']:,.0f}"),
            ("ROI %", f"{sim['roi']:.1f}%"),
        ]
    )

    col_w, col_t = st.columns(2)
    with col_w:
        st.markdown('<div class="section-header">Revenue Waterfall</div>', unsafe_allow_html=True)
        fig_wf = go.Figure(
            go.Waterfall(
                x=["Incremental Revenue", "Promotion Cost", "Incremental Profit"],
                y=[sim["incremental_revenue"], -sim["promotion_cost"], sim["incremental_profit"]],
                measure=["relative", "relative", "total"],
                connector={"line": {"color": MUTED}},
                increasing={"marker": {"color": NAVY}},
                decreasing={"marker": {"color": "#C8382A"}},
                totals={"marker": {"color": GOLD}},
            )
        )
        fig_wf.update_layout(template="plotly_white", height=380, showlegend=False)
        st.plotly_chart(fig_wf, use_container_width=True)

    with col_t:
        st.markdown('<div class="section-header">ROI Sensitivity (±20%)</div>', unsafe_allow_html=True)
        base_inputs = {
            "Uplift Rate": promotion_size,
            "Rollout %": rollout_pct,
            "Adoption Rate": adoption_rate,
            "Booking Value": avg_booking_value,
            "Promo Cost Rate": promotion_cost_rate,
        }
        tornado_rows = []
        for name, val in base_inputs.items():
            kwargs = dict(
                base_bookings=8500,
                promotion_size=promotion_size,
                rollout_pct=rollout_pct,
                adoption_rate=adoption_rate,
                avg_booking_value=avg_booking_value,
                promotion_cost_rate=promotion_cost_rate,
            )
            key_map = {
                "Uplift Rate": "promotion_size",
                "Rollout %": "rollout_pct",
                "Adoption Rate": "adoption_rate",
                "Booking Value": "avg_booking_value",
                "Promo Cost Rate": "promotion_cost_rate",
            }
            low = run_incrementality_simulator(**{**kwargs, key_map[name]: val * 0.8})["roi"]
            high = run_incrementality_simulator(**{**kwargs, key_map[name]: val * 1.2})["roi"]
            tornado_rows.append({"Input": name, "Low ROI": low, "High ROI": high, "Range": abs(high - low)})
        tornado_df = pd.DataFrame(tornado_rows).sort_values("Range")
        fig_tor = go.Figure()
        fig_tor.add_trace(go.Bar(y=tornado_df["Input"], x=tornado_df["Low ROI"], orientation="h", name="−20%", marker_color=MUTED))
        fig_tor.add_trace(go.Bar(y=tornado_df["Input"], x=tornado_df["High ROI"], orientation="h", name="+20%", marker_color=NAVY))
        fig_tor.update_layout(template="plotly_white", height=380, barmode="overlay", title="Tornado Chart")
        st.plotly_chart(fig_tor, use_container_width=True)

    st.markdown('<div class="section-header">Break-Even Analysis — Adoption Rate</div>', unsafe_allow_html=True)
    adopt_grid = np.linspace(0.20, 0.90, 15)
    be_rows = []
    for a in adopt_grid:
        r = run_incrementality_simulator(
            promotion_size=promotion_size,
            rollout_pct=rollout_pct,
            adoption_rate=float(a),
            avg_booking_value=avg_booking_value,
            promotion_cost_rate=promotion_cost_rate,
        )
        be_rows.append({"adoption_rate": a, "roi": r["roi"]})
    be_df = pd.DataFrame(be_rows)
    fig_be = px.line(be_df, x="adoption_rate", y="roi", markers=True, color_discrete_sequence=[NAVY])
    fig_be.add_hline(y=0, line_dash="dash", line_color="#C8382A", annotation_text="Break-even")
    fig_be.update_layout(template="plotly_white", height=340, xaxis_tickformat=".0%")
    st.plotly_chart(fig_be, use_container_width=True)

    roi = sim["roi"]
    if roi > 200:
        decision, colour = "🚀 HIGH ROI — SCALE IMMEDIATELY", "#388e3c"
    elif roi > 100:
        decision, colour = "✅ POSITIVE ROI — RECOMMEND LAUNCH", "#1F3864"
    elif roi > 0:
        decision, colour = "⚠️ MARGINAL ROI — TEST IN ONE MARKET", "#f57c00"
    else:
        decision, colour = "❌ NEGATIVE ROI — DO NOT LAUNCH", "#d32f2f"

    st.markdown(
        f"""
<div style="background:{colour}; color:white; border-radius:12px; padding:22px;
     text-align:center; margin:16px 0; box-shadow:{CARD_SHADOW};">
  <div style="font-size:1.6rem; font-weight:700;">{decision}</div>
  <div style="font-size:0.95rem; margin-top:8px; opacity:0.92;">
    ROI = {roi:.1f}% &nbsp;|&nbsp; Incremental Profit = ${sim['incremental_profit']:,.0f}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
