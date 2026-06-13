# 🔬 Marketplace Causal Inference & Incrementality Engine

**Estimating the true business impact of marketplace interventions**  
Built by Sherriff Abdul-Hamid | [poverty360.org](https://poverty360.org) | [github.com/S-ABDUL-AI](https://github.com/S-ABDUL-AI)

## Executive Case Study

**Business Question:** Did Airbnb's New Host Onboarding Program cause booking growth, or would growth have happened anyway?

| Finding | Result |
|---------|--------|
| DiD ATT (monthly bookings) | +1,240 per treated market |
| Synthetic control cumulative effect | +22,800 bookings over 18 months |
| PSM ATT (user level) | +0.34 bookings per user |
| IV estimate (bias-corrected) | +0.29 bookings per user |
| Event study pre-trends | No violation (p > 0.05) |
| Method agreement | 5 of 5 methods significant |

**Recommendation:** Strong causal evidence. Scale the programme nationally.

## Five Identification Strategies

| Method | When to Use | Key Assumption |
|--------|-------------|----------------|
| Difference-in-Differences | Panel data, clear pre/post | Parallel trends |
| Synthetic Control | Single treated unit | Donor pool representativeness |
| Propensity Score Matching | Observational, selection bias | No unmeasured confounders |
| Instrumental Variables | Endogenous treatment selection | Instrument relevance + exclusion |
| Event Study | Test parallel trends + dynamics | No anticipation effects |

## Target Applications

| Role | How This Project Applies |
|------|--------------------------|
| Airbnb Senior Staff Analytics | Marketplace intervention evaluation |
| Uber/Lyft Marketplace Science | Driver/rider incentive incrementality |
| DoorDash/Instacart Economics | Promotion ROI and selection bias |
| McKinsey/BCG Analytics | Client programme impact evaluation |
| Government evaluation teams | Policy programme causal assessment |

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
MARKETPLACE_CAUSAL_INFERENCE_INCREMENTALITY_ENGINE/
├── app.py              # Streamlit dashboard (7 tabs)
├── model.py            # Simulation and causal inference logic
├── requirements.txt    # Python dependencies
└── README.md
```

## Data

All data in this application is **fully synthetic**, generated programmatically 
using a calibrated statistical data-generating process (DGP) in `model.py`.

**No real user data, proprietary business data, or scraped data is used.**

The synthetic data is designed to reproduce realistic statistical properties 
observed in two-sided travel and service marketplaces:

| Parameter | Calibration Basis |
|-----------|------------------|
| Baseline booking rates | Published Airbnb investor reports and academic marketplace studies |
| Seasonal patterns | U.S. domestic travel seasonality (BTS data) |
| Price distributions | Airbnb public listing data and academic pricing research |
| Treatment effect sizes | Typical A/B test effect sizes in e-commerce (0.05–0.20 range) |
| User tenure distributions | Published churn and retention benchmarks for marketplace platforms |
| Network effect parameters | Academic literature on two-sided marketplace interference |

**Why synthetic data?**

Production marketplace data is proprietary and cannot be shared publicly. 
Synthetic data allows full methodological transparency — every assumption 
is explicit in `model.py` and can be inspected, challenged, or modified. 
This is consistent with best practices in reproducible research and 
responsible data science.

**To use with real data:**

Replace the `simulate_market_panel()` and `simulate_user_panel()` functions 
in `model.py` with your own data loading functions. The analytical pipeline 
in `app.py` requires no changes as long as the DataFrame schema matches.

## Author

**Sherriff Abdul-Hamid**  
Data Scientist · Applied Economist · Causal Inference  

[poverty360.org](https://poverty360.org) | [LinkedIn](https://www.linkedin.com/in/abdul-hamid-sherriff-08583354/) | [GitHub](https://github.com/S-ABDUL-AI)
