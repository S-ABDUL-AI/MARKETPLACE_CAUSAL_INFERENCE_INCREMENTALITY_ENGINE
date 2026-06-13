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

## Author

**Sherriff Abdul-Hamid**  
Data Scientist · Applied Economist · Causal Inference  

[poverty360.org](https://poverty360.org) | [LinkedIn](https://www.linkedin.com/in/abdul-hamid-sherriff-08583354/) | [GitHub](https://github.com/S-ABDUL-AI)
