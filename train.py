"""
GLD (SPDR Gold Shares ETF) — training & honest evaluation.

This script does three things:

  1. REPRODUCES the standard tutorial result (random train/test split) -> R2 ~= 0.99
  2. PROVES that number is an artifact of temporal leakage, by changing ONE thing:
     a chronological split instead of a random one -> R2 collapses to negative.
  3. Trains and ships an honestly-evaluated model, with the feature ranges recorded
     so the app can refuse to extrapolate.

Why the naive number is wrong
-----------------------------
The rows are daily observations of correlated assets. Adjacent days are nearly
identical. A random split therefore puts day N in train and day N+1 in test, so the
model is effectively looking up an answer it has already memorised. That is temporal
leakage. A chronological split (train on the past, test on the future) is the only
honest evaluation for time-ordered data.

Usage:
    python train.py                 # expects gld_price_data.csv next to this file
    DATA=path/to.csv python train.py
"""

import os
import json
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA", os.path.join(HERE, "gld_price_data.csv"))

FEATURES = ["SPX", "USO", "SLV", "EUR/USD"]
TARGET = "GLD"
TEST_FRAC = 0.2
SEED = 42          # pinned: the old model had random_state=None and was unreproducible
OUT_MODEL = os.path.join(HERE, "model.pkl")
OUT_METRICS = os.path.join(HERE, "metrics.json")
DOCS = os.path.join(HERE, "docs")
os.makedirs(DOCS, exist_ok=True)


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def score(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
    }


# ----------------------------------------------------------------- load
df = pd.read_csv(DATA)
df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
df = df.sort_values("Date").reset_index(drop=True)

X = df[FEATURES].values
y = df[TARGET].values
n_split = int(len(df) * (1 - TEST_FRAC))

print(f"rows={len(df)}  {df.Date.min().date()} -> {df.Date.max().date()}")
print(f"target = {TARGET} (SPDR Gold Shares ETF share price, NOT gold per troy ounce)")
print(f"{TARGET} range: ${y.min():.2f} - ${y.max():.2f}\n")

results = {}

# ------------------------------------------- 1. the naive tutorial result
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_FRAC, random_state=SEED)
naive = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
results["naive_random_split"] = score(yte, naive.predict(Xte))
print("1) NAIVE  same-day features + RANDOM split (the standard tutorial)")
print(f"   R2={results['naive_random_split']['r2']:.4f}  MAE=${results['naive_random_split']['mae']:.2f}")

# ------------------------------------------- 2. honest chronological split
Xtr, Xte = X[:n_split], X[n_split:]
ytr, yte = y[:n_split], y[n_split:]
honest = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
pred_honest = honest.predict(Xte)
results["honest_chronological_split"] = score(yte, pred_honest)
print("2) HONEST same-day features + CHRONOLOGICAL split  (only the split changed)")
print(f"   R2={results['honest_chronological_split']['r2']:.4f}  MAE=${results['honest_chronological_split']['mae']:.2f}")

# ------------------------------------------- 3. baselines
persistence = y[n_split - 1:-1]                     # "tomorrow = today"
results["baseline_persistence"] = score(yte, persistence)
mean_pred = np.full_like(yte, ytr.mean())
results["baseline_train_mean"] = score(yte, mean_pred)
lin = LinearRegression().fit(Xtr, ytr)
results["linear_regression_chronological"] = score(yte, lin.predict(Xte))
print("3) BASELINES (chronological)")
print(f"   persistence 'tomorrow=today' : R2={results['baseline_persistence']['r2']:.4f}  MAE=${results['baseline_persistence']['mae']:.2f}")
print(f"   predict train mean           : R2={results['baseline_train_mean']['r2']:.4f}")
print(f"   linear regression            : R2={results['linear_regression_chronological']['r2']:.4f}")

# ------------------------------------------- 4. honest forecasting (returns)
d = df.copy()
for c in FEATURES + [TARGET]:
    d[f"{c}_ret"] = d[c].pct_change()
d["target_ret"] = d[TARGET].pct_change().shift(-1)
d = d.dropna().reset_index(drop=True)
RF_FEATS = [f"{c}_ret" for c in FEATURES + [TARGET]]
ns = int(len(d) * (1 - TEST_FRAC))
fXtr, fXte = d[RF_FEATS].values[:ns], d[RF_FEATS].values[ns:]
fytr, fyte = d["target_ret"].values[:ns], d["target_ret"].values[ns:]
fc = RandomForestRegressor(n_estimators=300, min_samples_leaf=20, random_state=SEED, n_jobs=-1).fit(fXtr, fytr)
fp = fc.predict(fXte)
results["next_day_return_forecast"] = {
    **score(fyte, fp),
    "directional_accuracy": float((np.sign(fp) == np.sign(fyte)).mean()),
}
print("4) HONEST FORECAST  next-day GLD return from today's returns")
print(f"   R2={results['next_day_return_forecast']['r2']:.4f}  "
      f"directional_accuracy={results['next_day_return_forecast']['directional_accuracy']*100:.1f}%  (coin flip=50%)")

# ------------------------------------------- distribution shift evidence
shift = {
    "train_period": [str(df.Date[0].date()), str(df.Date[n_split - 1].date())],
    "test_period": [str(df.Date[n_split].date()), str(df.Date.iloc[-1].date())],
    "train_SPX_range": [float(df.SPX[:n_split].min()), float(df.SPX[:n_split].max())],
    "test_SPX_range": [float(df.SPX[n_split:].min()), float(df.SPX[n_split:].max())],
}
print("\n   WHY it collapses -> the test period is out-of-distribution:")
print(f"   train SPX {shift['train_SPX_range'][0]:.0f}-{shift['train_SPX_range'][1]:.0f} | "
      f"test SPX {shift['test_SPX_range'][0]:.0f}-{shift['test_SPX_range'][1]:.0f}")
print("   Random Forests cannot extrapolate beyond the range they were trained on.")

# ------------------------------------------- plots
fig, ax = plt.subplots(figsize=(7, 4.2))
names = ["RF\n(random split)", "RF\n(chronological)", "Persistence\nbaseline", "Linear reg\n(chronological)"]
vals = [results["naive_random_split"]["r2"], results["honest_chronological_split"]["r2"],
        results["baseline_persistence"]["r2"], results["linear_regression_chronological"]["r2"]]
cols = ["#d62728", "#d62728", "#2ca02c", "#7f7f7f"]
bars = ax.bar(names, vals, color=cols)
ax.axhline(0, color="black", lw=1)
ax.set_ylabel("R² on test set")
ax.set_title("The 0.99 R² is an artifact of temporal leakage")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.09), f"{v:.3f}",
            ha="center", fontweight="bold")
ax.set_ylim(min(vals) - 0.25, 1.2)
fig.tight_layout(); fig.savefig(os.path.join(DOCS, "leakage_comparison.png"), dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
test_dates = df.Date[n_split:]
ax.plot(test_dates, yte, label="Actual GLD", lw=1.6, color="#111")
ax.plot(test_dates, pred_honest, label=f"RF chronological (R²={results['honest_chronological_split']['r2']:.2f})",
        lw=1.4, color="#d62728", alpha=.85)
ax.plot(test_dates, persistence, label=f"Persistence (R²={results['baseline_persistence']['r2']:.2f})",
        lw=1.2, color="#2ca02c", alpha=.85)
ax.set_ylabel("GLD ETF price (USD)"); ax.set_title("Held-out future period: model vs baseline")
ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(os.path.join(DOCS, "predictions_vs_actual.png"), dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.6))
imp = honest.feature_importances_
order = np.argsort(imp)
ax.barh([FEATURES[i] for i in order], imp[order], color="#8b5cf6")
ax.set_xlabel("Feature importance"); ax.set_title("SLV (silver) dominates — same-day correlation, not forecasting")
fig.tight_layout(); fig.savefig(os.path.join(DOCS, "feature_importance.png"), dpi=130); plt.close(fig)

# ------------------------------------------- ship artifact
# Metrics above are from the chronological hold-out (the honest number).
# The deployed estimator is refit on the full history so it covers the widest
# in-distribution range; this is stated explicitly in the README and the app.
deployed = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1).fit(X, y)

bundle = {
    "model": deployed,
    "features": FEATURES,
    "target": TARGET,
    "target_description": "SPDR Gold Shares (GLD) ETF share price in USD - NOT gold per troy ounce",
    "feature_ranges": {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES},
    "target_range": [float(y.min()), float(y.max())],
    "data_period": [str(df.Date.min().date()), str(df.Date.max().date())],
    "n_rows": int(len(df)),
    "feature_importances": {f: float(v) for f, v in zip(FEATURES, deployed.feature_importances_)},
    "metrics": results,
    "sklearn_version": sklearn.__version__,
    "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    "seed": SEED,
}
with open(OUT_MODEL, "wb") as f:
    pickle.dump(bundle, f)

payload = {k: v for k, v in bundle.items() if k != "model"}
payload["distribution_shift"] = shift
with open(OUT_METRICS, "w") as f:
    json.dump(payload, f, indent=2)

print(f"\nsaved -> {OUT_MODEL}")
print(f"saved -> {OUT_METRICS}")
print(f"saved -> {DOCS}/leakage_comparison.png, predictions_vs_actual.png, feature_importance.png")
print(f"sklearn {sklearn.__version__}  (pin this in requirements.txt)")
print("DONE.")
