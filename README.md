# GLD ETF Price Estimator — and why this dataset's famous 0.99 R² is fake

A Streamlit app that estimates the **SPDR Gold Shares (GLD) ETF price** from same-day market
indicators — and, more importantly, a worked demonstration that the **R² ≈ 0.99** everyone
reports on this dataset is an artifact of **temporal leakage**.

> **The finding:** the same Random Forest, on the same features and the same data, scores
> **R² = 0.99** with a random train/test split and **R² = −0.45** with a chronological one.
> A negative R² means it performs *worse than predicting the average price every day*.
> Meanwhile a one-line baseline — *"tomorrow's price = today's price"* — scores **R² = 0.96**
> and beats the model outright.

**Live demo:** _(https://gold-price-prediction-app-vm3tonbwc2prswwiopatsi.streamlit.app/)_

---

## What this model actually predicts

**GLD — the SPDR Gold Shares ETF share price (~$70–$185).**

It is **not** the price of gold per troy ounce (~$2,000+). GLD trades at roughly 1/10th of spot
gold. An earlier version of this project labelled the output "Gold Price (USD)" and displayed
values like `$119.28`, which is wrong by a factor of ~20. That is fixed.

| | |
|---|---|
| **Target** | `GLD` — SPDR Gold Shares ETF share price (USD) |
| **Features** | `SPX` (S&P 500), `USO` (oil ETF), `SLV` (silver ETF), `EUR/USD` |
| **Data** | 2,290 daily observations, 2 Jan 2008 – 16 May 2018 |
| **Model** | RandomForestRegressor, 100 trees, `random_state=42` |

---

## Results — evaluated honestly

All rows use the **same model and the same features**. Only the evaluation changes.

| Approach | R² | MAE |
|---|---:|---:|
| Random split, same-day features *(the standard tutorial)* | **0.9900** | $1.24 |
| **Chronological split, same-day features** *(honest)* | **−0.4534** | $4.49 |
| Baseline: linear regression (chronological) | −0.4440 | $4.36 |
| Baseline: predict training mean | −0.1460 | — |
| **Baseline: "tomorrow = today"** *(one line of code)* | **0.9583** | **$0.73** |

![Leakage comparison](docs/leakage_comparison.png)

### Can gold actually be forecast?

Reframed properly — predict **tomorrow's return** from **today's** returns:

| Metric | Value |
|---|---|
| R² (next-day return) | −0.0503 |
| Directional accuracy | **53.3%** (coin flip = 50%) |

Barely distinguishable from chance. That is not a failure of this model; it is what the
efficient-market literature predicts. **Reporting this honestly is worth more than reporting a
0.99 that means nothing.**

![Predictions vs actual](docs/predictions_vs_actual.png)

---

## Why the 0.99 is an illusion

**1. Temporal leakage.** These are daily observations of correlated assets. Monday and Tuesday
look nearly identical. A random split puts Monday in train and Tuesday in test — so the model is
looking up an answer it has already memorised. It never has to generalise. For time-ordered data,
a chronological split (train on the past, test on the future) is the only honest evaluation.

**2. Distribution shift + no extrapolation.** The held-out future period is out of distribution:

| | Train | Test |
|---|---|---|
| SPX range | 677 – 2131 | **2001 – 2873** |

The test period sits almost entirely *above* anything the model saw. Random Forests **cannot
extrapolate** — they only average values from leaves already built — so the model flatlines and
R² goes negative.

**3. It was never forecasting anyway.** Feature importances from the trained forest:

![Feature importance](docs/feature_importance.png)

`SLV` (silver) accounts for **~77%** of the model's decisions. Gold and silver are both precious
metals moving together on the *same day*. The model is really answering *"given today's silver
price, what is today's gold price?"* — an interpolation between correlated assets, not a forecast.
If you already know today's silver price, you could just look up today's gold price.

---

## Consequences for the app

Because a Random Forest silently clamps to its nearest leaf outside the training range, feeding it
2026 market values (SPX ≈ 6,000) produces a **confident, meaningless number** — the old app would
happily print `$162.21`. The app now **refuses to estimate** when any input falls outside the
trained range, and explains why.

---

## Methodology

- **Chronological 80/20 split** — no shuffling. Train on the past, test on the future.
- **Baselines first.** Persistence and linear regression, so "good" is measured against something.
- **Both framings evaluated:** contemporaneous estimation *and* next-day return forecasting.
- **`random_state=42` pinned** everywhere. The previous model had `random_state=None` and was
  not reproducible.
- **Metrics** come from the chronological hold-out. The deployed artifact is then refit on the
  full history to widen its in-distribution range — stated here and in the app rather than hidden.

---

## Run locally

```bash
# 1. install (scikit-learn is pinned to match model.pkl — see requirements.txt)
pip install -r requirements.txt

# 2. (optional) retrain and regenerate all metrics + charts
#    dataset: https://www.kaggle.com/datasets/altruistdelhite04/gold-price-data
#    save it next to train.py as gld_price_data.csv
python train.py

# 3. run the app
streamlit run app.py
```

---

## Project structure

```
.
├── app.py            # Streamlit app: estimator + the case study
├── train.py          # training, leakage demonstration, baselines, charts
├── model.pkl         # bundle: model + feature ranges + metrics + provenance
├── metrics.json      # all reported numbers, machine-readable
├── requirements.txt  # pinned (scikit-learn==1.6.1 must match the pickle)
└── docs/             # generated charts
```

---

## What was fixed (engineering notes)

This project began as a standard tutorial build. Reviewing it later surfaced several real problems:

- **Mislabelled target.** The app reported the GLD ETF price as "Gold Price (USD)" — wrong by ~20×.
- **Leaked evaluation.** A random split on time-series data inflated R² from −0.45 to 0.99.
- **No baselines.** Without a persistence baseline there was nothing to prove the model added value.
  It turns out it didn't.
- **Silent extrapolation.** No guard against out-of-range inputs, so modern market values produced
  confident nonsense.
- **Unpinned dependencies.** `model.pkl` was created with scikit-learn 1.6.1 while
  `requirements.txt` pinned nothing, so each rebuild pulled the latest version and triggered
  `InconsistentVersionWarning` ("may lead to ... invalid results").
- **Missing dependency.** `pandas` was imported but unlisted; it only worked via Streamlit's
  transitive dependency.
- **No caching.** A 16 MB model was unpickled on *every* Streamlit rerun. Now `@st.cache_resource`.
- **Fabricated "Model Insights."** The old app printed hardcoded if/else strings under a heading
  implying they came from the model. Replaced with the forest's real feature importances.
- **No training code.** The repo shipped only a `.pkl`, making the model unverifiable and
  unreproducible. `train.py` now regenerates everything from scratch.

---

## Limitations

- **Not a forecaster.** The estimator is contemporaneous by construction.
- **Stale data.** Training data ends May 2018; the model is unusable at today's market levels
  (hence the input guard). Retraining on current data is required for present-day use.
- **Not investment advice.** Educational project.

## Data

[Gold Price Data](https://www.kaggle.com/datasets/altruistdelhite04/gold-price-data) — 2,290 daily
rows (2008–2018). `GLD` is the SPDR Gold Shares ETF, not spot gold.
