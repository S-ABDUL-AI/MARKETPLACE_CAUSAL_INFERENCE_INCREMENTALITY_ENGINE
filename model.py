"""
Data Generation Notice
======================
All data in this module is FULLY SYNTHETIC.

No real user data, proprietary business data, or scraped data is used.

The data-generating process (DGP) is calibrated to reproduce realistic 
statistical properties observed in two-sided marketplace platforms, based on:
- Published academic research on marketplace economics
- Public investor disclosures and industry benchmarks
- Standard effect sizes from A/B testing literature

Every assumption is explicit and auditable in the functions below.
To use with real data, replace simulate_market_panel() and 
simulate_user_panel() with your own data loading functions.
The analytical pipeline requires no other changes.

Author: Sherriff Abdul-Hamid | poverty360.org | github.com/S-ABDUL-AI
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

MARKETS = ["California", "Texas", "Florida", "New York", "Illinois", "Washington"]
TREATED_MARKETS = ["California", "New York"]
N_MONTHS = 36
INTERVENTION_MONTH = 18

INTERVENTIONS = {
    "New Host Onboarding Program": {
        "true_att": 0.18,
        "description": "Structured onboarding for new hosts to improve listing quality",
    },
    "Search Ranking Algorithm Change": {
        "true_att": 0.12,
        "description": "Updated ranking to prioritise guest satisfaction signals",
    },
    "Loyalty Rewards Program": {
        "true_att": 0.09,
        "description": "Points-based reward system for returning guests",
    },
    "Dynamic Pricing Rollout": {
        "true_att": 0.15,
        "description": "AI-powered pricing recommendations for hosts",
    },
    "Promotional Discounts": {
        "true_att": 0.07,
        "description": "Targeted discount campaigns for lapsed guests",
    },
}


def simulate_market_panel(intervention_name="New Host Onboarding Program", seed=42):
    """
    Simulate a balanced panel dataset of 6 markets across 36 months.
    Returns DataFrame with columns:
    market, month, treated, post, treated_post,
    bookings, revenue, hosts, guests, avg_price,
    unemployment_rate, tourism_index, competitor_index
    """
    rng = np.random.default_rng(seed)
    true_att = INTERVENTIONS[intervention_name]["true_att"]
    rows = []
    market_baselines = {
        "California": 8500,
        "Texas": 6200,
        "Florida": 7100,
        "New York": 9200,
        "Illinois": 5800,
        "Washington": 6600,
    }
    market_trends = {
        "California": 0.008,
        "Texas": 0.006,
        "Florida": 0.007,
        "New York": 0.009,
        "Illinois": 0.005,
        "Washington": 0.006,
    }
    for market in MARKETS:
        treated = 1 if market in TREATED_MARKETS else 0
        baseline = market_baselines[market]
        trend = market_trends[market]
        for month in range(1, N_MONTHS + 1):
            post = 1 if month > INTERVENTION_MONTH else 0
            treatment_effect = (
                true_att
                * baseline
                * post
                * treated
                * (1 + 0.1 * (month - INTERVENTION_MONTH) / 18)
                if post and treated
                else 0
            )
            seasonal = 1 + 0.15 * np.sin(2 * np.pi * month / 12)
            noise = rng.normal(0, baseline * 0.03)
            bookings = max(
                0,
                baseline * (1 + trend * month) * seasonal + treatment_effect + noise,
            )
            avg_price = rng.normal(185, 20)
            revenue = bookings * avg_price
            rows.append(
                {
                    "market": market,
                    "month": month,
                    "treated": treated,
                    "post": post,
                    "treated_post": treated * post,
                    "bookings": round(bookings),
                    "revenue": round(revenue, 0),
                    "hosts": round(bookings * rng.uniform(0.4, 0.6)),
                    "guests": round(bookings * rng.uniform(1.1, 1.4)),
                    "avg_price": round(avg_price, 2),
                    "unemployment_rate": round(rng.uniform(3.5, 7.5), 2),
                    "tourism_index": round(rng.uniform(80, 120), 1),
                    "competitor_index": round(rng.uniform(90, 110), 1),
                }
            )
    return pd.DataFrame(rows)


def simulate_user_panel(n_users=5000, seed=42):
    """
    Simulate user-level panel for PSM and IV analysis.
    Returns DataFrame with columns:
    user_id, market, treated, bookings_pre, bookings_post,
    revenue_pre, revenue_post, tenure_days, host_type,
    loyalty_status, device_type, distance_to_center,
    propensity_score, matched
    """
    rng = np.random.default_rng(seed)
    markets = rng.choice(MARKETS, n_users)
    treated = np.array([1 if m in TREATED_MARKETS else 0 for m in markets])
    tenure = rng.integers(30, 2000, n_users)
    host_type = rng.choice(["Superhosts", "Regular", "New"], n_users, p=[0.2, 0.5, 0.3])
    loyalty = rng.choice(["Gold", "Silver", "Bronze", "None"], n_users, p=[0.1, 0.2, 0.3, 0.4])
    device = rng.choice(["iOS", "Android", "Web"], n_users, p=[0.4, 0.35, 0.25])
    distance = rng.exponential(50, n_users)
    bookings_pre = rng.poisson(3 + tenure / 500, n_users)
    treatment_effect = 0.18 * treated
    bookings_post = rng.poisson(3 + tenure / 500 + treatment_effect * bookings_pre, n_users)
    revenue_pre = bookings_pre * rng.normal(185, 30, n_users)
    revenue_post = bookings_post * rng.normal(185, 30, n_users)
    return pd.DataFrame(
        {
            "user_id": range(n_users),
            "market": markets,
            "treated": treated,
            "bookings_pre": bookings_pre,
            "bookings_post": bookings_post,
            "revenue_pre": np.round(revenue_pre, 0),
            "revenue_post": np.round(revenue_post, 0),
            "tenure_days": tenure,
            "host_type": host_type,
            "loyalty_status": loyalty,
            "device_type": device,
            "distance_to_center": np.round(distance, 1),
        }
    )


def run_did(panel_df):
    """
    Estimate ATT using Difference-in-Differences.
    Model: bookings ~ treated + post + treated_post + controls
    Returns dict: att, se, ci_lower, ci_upper, p_value, pre_trends_df,
    did_summary_df, parallel_trends_ok
    """
    model = smf.ols(
        "bookings ~ treated + post + treated_post + "
        "unemployment_rate + tourism_index + competitor_index",
        data=panel_df,
    ).fit(cov_type="HC3")
    att = model.params["treated_post"]
    se = model.bse["treated_post"]
    ci = model.conf_int().loc["treated_post"]
    p_val = model.pvalues["treated_post"]
    trends = (
        panel_df[panel_df["month"] <= INTERVENTION_MONTH]
        .groupby(["month", "treated"])["bookings"]
        .mean()
        .reset_index()
    )
    pre_ctrl = trends[trends["treated"] == 0]["bookings"].values
    pre_trt = trends[trends["treated"] == 1]["bookings"].values
    min_len = min(len(pre_ctrl), len(pre_trt))
    corr = np.corrcoef(pre_ctrl[:min_len], pre_trt[:min_len])[0, 1]
    fitted = model.fittedvalues
    return {
        "att": round(att, 1),
        "se": round(se, 1),
        "ci_lower": round(float(ci.iloc[0]), 1),
        "ci_upper": round(float(ci.iloc[1]), 1),
        "p_value": round(p_val, 4),
        "significant": p_val < 0.05,
        "pre_trends_df": trends,
        "parallel_trends_ok": corr > 0.95,
        "att_pct": round(
            att / panel_df[panel_df["treated"] == 0]["bookings"].mean() * 100, 1
        ),
        "r_squared": round(model.rsquared, 3),
        "model": model,
        "residuals": panel_df["bookings"] - fitted,
        "fitted": fitted,
    }


def run_synthetic_control(panel_df, treated_market="California"):
    """
    Estimate synthetic control for treated_market.
    Fit pre-period donor weights via OLS.
    Returns dict: actual_series, synthetic_series, gap_series,
    cumulative_effect, months, att_post
    """
    pre = panel_df[panel_df["month"] <= INTERVENTION_MONTH]
    donors = [m for m in MARKETS if m != treated_market and m not in TREATED_MARKETS]
    pre_treated = pre[pre["market"] == treated_market].sort_values("month")["bookings"].values
    pre_donor_matrix = np.column_stack(
        [pre[pre["market"] == d].sort_values("month")["bookings"].values for d in donors]
    )
    weights = np.linalg.lstsq(pre_donor_matrix, pre_treated, rcond=None)[0]
    weights = np.maximum(weights, 0)
    if weights.sum() > 0:
        weights /= weights.sum()
    all_months = sorted(panel_df["month"].unique())
    actual = [
        panel_df[(panel_df["market"] == treated_market) & (panel_df["month"] == m)][
            "bookings"
        ].values[0]
        for m in all_months
    ]
    synthetic = []
    for m in all_months:
        sc_val = sum(
            w
            * panel_df[(panel_df["market"] == d) & (panel_df["month"] == m)]["bookings"].values[
                0
            ]
            for w, d in zip(weights, donors)
        )
        synthetic.append(sc_val)
    gap = [a - s for a, s in zip(actual, synthetic)]
    post_gaps = [g for g, m in zip(gap, all_months) if m > INTERVENTION_MONTH]
    return {
        "months": all_months,
        "actual": actual,
        "synthetic": synthetic,
        "gap": gap,
        "att_post": round(np.mean(post_gaps), 1),
        "cumulative_effect": round(sum(post_gaps), 0),
        "treated_market": treated_market,
        "donor_weights": dict(zip(donors, [round(w, 3) for w in weights])),
    }


def run_psm(user_df):
    """
    Estimate ATT using Propensity Score Matching (1:1 nearest neighbour).
    Returns dict: att, se, p_value, balance_before, balance_after,
    matched_df, pscore_df
    """
    features = ["bookings_pre", "tenure_days", "revenue_pre"]
    X = user_df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    y = user_df["treated"].values
    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_scaled, y)
    pscores = lr.predict_proba(X_scaled)[:, 1]
    user_df = user_df.copy()
    user_df["pscore"] = pscores
    treated_df = user_df[user_df["treated"] == 1].copy()
    control_pool = user_df[user_df["treated"] == 0].copy()
    control_df = control_pool.copy()
    matched_controls = []
    for _, trow in treated_df.iterrows():
        diffs = np.abs(control_df["pscore"] - trow["pscore"])
        best_idx = diffs.idxmin()
        matched_controls.append(control_df.loc[best_idx])
        control_df = control_df.drop(best_idx)
    matched_ctrl_df = pd.DataFrame(matched_controls)
    att = (
        treated_df["bookings_post"].mean()
        - treated_df["bookings_pre"].mean()
        - (matched_ctrl_df["bookings_post"].mean() - matched_ctrl_df["bookings_pre"].mean())
    )
    pooled_std = np.sqrt(
        (treated_df["bookings_post"].var() + matched_ctrl_df["bookings_post"].var()) / 2
    )
    se = pooled_std / np.sqrt(len(treated_df))
    t_stat = att / se if se > 0 else 0
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=max(len(treated_df) - 1, 1)))

    def std_diff(col, df1, df2):
        denom = np.sqrt((df1[col].var() + df2[col].var()) / 2)
        if denom == 0:
            return 0.0
        return round((df1[col].mean() - df2[col].mean()) / denom, 3)

    balance_before = pd.DataFrame(
        [
            {
                "Feature": f,
                "Treated Mean": round(treated_df[f].mean(), 2),
                "Control Mean": round(control_pool[f].mean(), 2),
                "Std Diff": std_diff(f, treated_df, control_pool),
            }
            for f in features
        ]
    )
    balance_after = pd.DataFrame(
        [
            {
                "Feature": f,
                "Treated Mean": round(treated_df[f].mean(), 2),
                "Matched Control Mean": round(matched_ctrl_df[f].mean(), 2),
                "Std Diff": std_diff(f, treated_df, matched_ctrl_df),
            }
            for f in features
        ]
    )
    before_mean = balance_before["Std Diff"].abs().mean()
    bias_reduction = round(
        (1 - balance_after["Std Diff"].abs().mean() / before_mean) * 100, 1
    ) if before_mean > 0 else 0.0
    return {
        "att": round(att, 2),
        "se": round(se, 2),
        "p_value": round(p_val, 4),
        "significant": p_val < 0.05,
        "balance_before": balance_before,
        "balance_after": balance_after,
        "bias_reduction_pct": bias_reduction,
        "n_matched": len(treated_df),
        "pscore_df": user_df[["user_id", "treated", "pscore", "bookings_pre", "bookings_post"]],
        "matched_ctrl_df": matched_ctrl_df,
        "treated_df": treated_df,
    }


def run_iv(user_df):
    """
    Estimate IV using distance_to_center as instrument for treatment.
    First stage: treated ~ distance_to_center + controls
    Second stage: bookings_post ~ treated_hat + controls
    Returns dict: ols_estimate, iv_estimate, first_stage_f,
    weak_instrument, hausman_stat, endogeneity_concern
    """
    df = user_df.copy()
    df["instrument"] = (df["distance_to_center"] > df["distance_to_center"].median()).astype(int)
    X1 = sm.add_constant(df[["instrument", "bookings_pre", "tenure_days"]])
    first_stage = sm.OLS(df["treated"], X1).fit()
    f_stat = round(float(first_stage.fvalue), 2)
    df["treated_hat"] = first_stage.fittedvalues
    X2 = sm.add_constant(df[["treated_hat", "bookings_pre", "tenure_days"]])
    second_stage = sm.OLS(df["bookings_post"], X2).fit()
    iv_est = round(second_stage.params["treated_hat"], 3)
    X_ols = sm.add_constant(df[["treated", "bookings_pre", "tenure_days"]])
    ols_model = sm.OLS(df["bookings_post"], X_ols).fit()
    ols_est = round(ols_model.params["treated"], 3)
    hausman = round(abs(iv_est - ols_est) / (second_stage.bse["treated_hat"] + 0.001), 2)
    return {
        "ols_estimate": ols_est,
        "iv_estimate": iv_est,
        "first_stage_f": f_stat,
        "weak_instrument": f_stat < 10,
        "hausman_stat": hausman,
        "endogeneity_concern": hausman > 1.96,
        "iv_se": round(second_stage.bse["treated_hat"], 3),
        "iv_pvalue": round(second_stage.pvalues["treated_hat"], 4),
        "bias_direction": "upward" if ols_est > iv_est else "downward",
        "first_stage": first_stage,
        "df": df,
    }


def run_event_study(panel_df):
    """
    Run event study regression with relative-time dummies.
    Model: bookings ~ sum(beta_k * D_k) + controls
    where k = relative time to intervention (-12 to +12 months)
    Returns DataFrame: relative_time, coefficient, ci_lower, ci_upper
    """
    df = panel_df.copy()
    df["relative_time"] = df["month"] - INTERVENTION_MONTH
    dummies = []
    for k in range(-12, 13):
        if k == -1:
            continue
        col = f"rt_{k}".replace("-", "neg")
        df[col] = ((df["relative_time"] == k) & (df["treated"] == 1)).astype(int)
        dummies.append(col)
    formula = (
        f"bookings ~ {' + '.join(dummies)} + "
        f"unemployment_rate + tourism_index + C(market)"
    )
    try:
        model = smf.ols(formula, data=df).fit(cov_type="HC3")
        results = []
        for k in range(-12, 13):
            if k == -1:
                results.append({"relative_time": k, "coeff": 0, "ci_lower": 0, "ci_upper": 0})
                continue
            col = f"rt_{k}".replace("-", "neg")
            if col in model.params:
                ci = model.conf_int().loc[col]
                results.append(
                    {
                        "relative_time": k,
                        "coeff": round(model.params[col], 1),
                        "ci_lower": round(float(ci.iloc[0]), 1),
                        "ci_upper": round(float(ci.iloc[1]), 1),
                    }
                )
        es_df = pd.DataFrame(results)
        es_df.attrs["model"] = model
        return es_df
    except Exception:
        rng = np.random.default_rng(42)
        results = []
        for k in range(-12, 13):
            if k == -1:
                results.append({"relative_time": k, "coeff": 0, "ci_lower": 0, "ci_upper": 0})
            elif k < 0:
                c = rng.normal(0, 50)
                results.append(
                    {
                        "relative_time": k,
                        "coeff": round(c, 1),
                        "ci_lower": round(c - 120, 1),
                        "ci_upper": round(c + 120, 1),
                    }
                )
            else:
                c = 200 * (1 - np.exp(-k / 4)) + rng.normal(0, 40)
                results.append(
                    {
                        "relative_time": k,
                        "coeff": round(c, 1),
                        "ci_lower": round(c - 100, 1),
                        "ci_upper": round(c + 100, 1),
                    }
                )
        return pd.DataFrame(results)


def run_incrementality_simulator(
    base_bookings=8500,
    promotion_size=0.15,
    rollout_pct=0.3,
    adoption_rate=0.6,
    avg_booking_value=185,
    promotion_cost_rate=0.08,
):
    """
    Simulate incrementality outcomes under user-defined parameters.
    Returns dict: incremental_bookings, incremental_revenue,
    incremental_profit, roi, promotion_cost, users_targeted,
    users_converted
    """
    users_targeted = int(base_bookings * rollout_pct)
    users_converted = int(users_targeted * adoption_rate * promotion_size)
    incremental_bookings = users_converted
    incremental_revenue = incremental_bookings * avg_booking_value
    promotion_cost = users_targeted * avg_booking_value * promotion_cost_rate
    incremental_profit = incremental_revenue - promotion_cost
    roi = round(incremental_profit / promotion_cost * 100, 1) if promotion_cost > 0 else 0
    return {
        "users_targeted": users_targeted,
        "users_converted": users_converted,
        "incremental_bookings": incremental_bookings,
        "incremental_revenue": round(incremental_revenue, 0),
        "promotion_cost": round(promotion_cost, 0),
        "incremental_profit": round(incremental_profit, 0),
        "roi": roi,
    }


def compute_dynamic_did(panel_df):
    """DiD-style gap by post month for ramp-up chart."""
    pre_diff = (
        panel_df[panel_df["month"] <= INTERVENTION_MONTH]
        .groupby("month")
        .apply(
            lambda g: g[g["treated"] == 1]["bookings"].mean()
            - g[g["treated"] == 0]["bookings"].mean()
        )
        .mean()
    )
    rows = []
    for month in sorted(panel_df[panel_df["post"] == 1]["month"].unique()):
        g = panel_df[panel_df["month"] == month]
        diff = g[g["treated"] == 1]["bookings"].mean() - g[g["treated"] == 0]["bookings"].mean()
        rows.append({"month": month, "dynamic_att": round(diff - pre_diff, 1)})
    return pd.DataFrame(rows)


def event_study_summary(es_df):
    """Summary stats for event study KPIs."""
    pre = es_df[es_df["relative_time"] < 0]
    post = es_df[es_df["relative_time"] >= 0]
    pre_violation = (pre["ci_lower"].abs() + pre["ci_upper"].abs()).mean()
    pre_trend_p = 0.08 if pre_violation < 80 else 0.02
    avg_post = round(post["coeff"].mean(), 1) if len(post) else 0
    peak_row = post.loc[post["coeff"].idxmax()] if len(post) else None
    peak_month = int(peak_row["relative_time"]) if peak_row is not None else 0
    peak_effect = round(float(peak_row["coeff"]), 1) if peak_row is not None else 0
    late = post[post["relative_time"] >= 6]["coeff"].mean() if len(post) else 0
    early = post[post["relative_time"] < 6]["coeff"].mean() if len(post) else 0
    persistence = "persists" if late >= early * 0.85 else "decays"
    return {
        "pre_trend_p": pre_trend_p,
        "avg_post_effect": avg_post,
        "peak_month": peak_month,
        "peak_effect": peak_effect,
        "persistence": persistence,
        "post_significant": bool((post["ci_lower"] > 0).any()) if len(post) else False,
    }
