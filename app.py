"""
GLD ETF Price Estimator + a case study in temporal leakage.

Two honest changes from the original version of this app:
  1. The target is labelled correctly. This model estimates the SPDR Gold Shares
     (GLD) ETF share price, which trades around $70-$185. It is NOT the price of
     gold per troy ounce (~$2,000+). The original app called it "Gold Price (USD)".
  2. The headline metric is the chronological-split R2, not the leaked random-split
     R2 that the standard tutorial reports.
"""

import os
import pickle

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GLD ETF Price Estimator",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

GOLD = "#D4AF37"
DOCS = "docs"

# ---------------------------------------------------------------- styling
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.2rem; max-width: 1150px; }
      h1, h2, h3 { letter-spacing: -0.02em; }

      /* hero cards for the headline comparison */
      .card {
        border-radius: 12px; padding: 20px 22px; height: 100%;
        border: 1px solid rgba(255,255,255,.08); background: #171A21;
      }
      .card.bad  { border-left: 3px solid #E05252; }
      .card.good { border-left: 3px solid #4CAF7D; }
      .card .lbl {
        font-size: .74rem; text-transform: uppercase; letter-spacing: .12em;
        color: #9BA1AD; margin-bottom: 6px;
      }
      .card .val {
        font-size: 2.5rem; font-weight: 700; line-height: 1.05;
        font-variant-numeric: tabular-nums;
      }
      .card .val.bad  { color: #E05252; }
      .card .val.good { color: #4CAF7D; }
      .card .sub { font-size: .82rem; color: #9BA1AD; margin-top: 8px; line-height: 1.45; }

      /* result banner */
      .result {
        border-radius: 12px; padding: 22px 24px; text-align: center;
        background: linear-gradient(135deg, rgba(212,175,55,.14), rgba(212,175,55,.04));
        border: 1px solid rgba(212,175,55,.35);
      }
      .result .lbl { font-size: .78rem; text-transform: uppercase; letter-spacing: .12em; color: #C9B978; }
      .result .val { font-size: 3rem; font-weight: 700; color: #D4AF37; font-variant-numeric: tabular-nums; }
      .result .sub { font-size: .84rem; color: #9BA1AD; }

      div[data-testid="stMetricValue"] { font-size: 1.7rem; font-variant-numeric: tabular-nums; }
      section[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,.07); }
      .stTabs [data-baseweb="tab"] { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- load
@st.cache_resource
def load_bundle():
    """Cached: the original app unpickled a 16 MB model on every single rerun."""
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


bundle = load_bundle()
model = bundle["model"]
FEATURES = bundle["features"]
RANGES = bundle["feature_ranges"]
M = bundle["metrics"]

LABELS = {
    "SPX": "S&P 500 Index (SPX)",
    "USO": "United States Oil Fund (USO)",
    "SLV": "iShares Silver Trust (SLV)",
    "EUR/USD": "EUR/USD exchange rate",
}


def card(kind, label, value, sub):
    st.markdown(
        f"""<div class="card {kind}">
              <div class="lbl">{label}</div>
              <div class="val {kind}">{value}</div>
              <div class="sub">{sub}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def show_chart(filename, caption):
    path = os.path.join(DOCS, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.caption(f"_(run `python train.py` to generate {path})_")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"### <span style='color:{GOLD}'>◆</span> GLD ETF Estimator", unsafe_allow_html=True)
    st.caption(
        f"Random Forest · {bundle['n_rows']:,} daily observations\n\n"
        f"{bundle['data_period'][0]} → {bundle['data_period'][1]}"
    )

    st.divider()
    st.markdown("**What this predicts**")
    st.info(
        "**GLD** — the SPDR Gold Shares **ETF share price** (~$70–$185).\n\n"
        "**Not** gold per troy ounce (~$2,000+). GLD trades at roughly 1/10th of spot gold."
    )

    st.divider()
    st.markdown("**Honest performance**")
    st.metric("R² — chronological split", f"{M['honest_chronological_split']['r2']:.3f}")
    st.metric("R² — random split (leaked)", f"{M['naive_random_split']['r2']:.3f}")
    st.caption("Same model. Same features. Only the split changed. → see the Case study tab.")

    st.divider()
    st.caption(
        f"Trained {bundle['trained_at']} · scikit-learn {bundle['sklearn_version']} · seed {bundle['seed']}"
    )

# ---------------------------------------------------------------- header
st.markdown(f"# <span style='color:{GOLD}'>◆</span> GLD ETF Price Estimator", unsafe_allow_html=True)
st.markdown(
    "Estimates the SPDR Gold Shares (GLD) ETF price from same-day market indicators — "
    "and shows why the 0.99 R² usually reported on this dataset **isn't real**."
)
st.warning(
    "**A same-day estimator, not a forecast.** It maps today's SPX/USO/SLV/EUR-USD to today's GLD. "
    "It does not predict the future. Educational project — not investment advice."
)

tab_predict, tab_study = st.tabs(["  Estimate  ", "  Case study: why 0.99 R² was fake  "])

# ================================================================ ESTIMATE
with tab_predict:
    st.subheader("Market inputs")
    st.caption(
        f"Training data covers {bundle['data_period'][0]} → {bundle['data_period'][1]}. "
        "Inputs outside that range are refused — see below."
    )

    defaults = {"SPX": 2725.78, "USO": 14.41, "SLV": 15.45, "EUR/USD": 1.182}
    cols = st.columns(2)
    vals = {}
    for i, f in enumerate(FEATURES):
        lo, hi = RANGES[f]
        with cols[i % 2]:
            vals[f] = st.number_input(
                LABELS[f], value=float(defaults[f]), help=f"Training range: {lo:,.2f} – {hi:,.2f}"
            )

    # ---- extrapolation guard -------------------------------------------------
    # A Random Forest CANNOT extrapolate: outside the training range it silently
    # clamps to its nearest leaf value and returns it with full confidence. The
    # original app had no guard, so 2026 market values (SPX ~6000) produced
    # confident nonsense. We refuse to pretend.
    out_of_range = [
        (f, vals[f], RANGES[f]) for f in FEATURES
        if not (RANGES[f][0] <= vals[f] <= RANGES[f][1])
    ]

    if out_of_range:
        st.error("**Out of training range — estimate suppressed.**")
        for f, v, (lo, hi) in out_of_range:
            st.write(f"- **{LABELS[f]}** = `{v:,.2f}` is outside the trained range `{lo:,.2f} – {hi:,.2f}`")
        st.info(
            "A Random Forest cannot extrapolate. Outside its training range it clamps to the nearest "
            f"leaf and returns a confident but meaningless number (never above ${bundle['target_range'][1]:.2f}). "
            "Rather than show that, this app refuses. Retraining on data through the present would be required."
        )

    if st.button("Estimate GLD price", type="primary", disabled=bool(out_of_range), use_container_width=True):
        x = pd.DataFrame([[vals[f] for f in FEATURES]], columns=FEATURES)
        pred = float(model.predict(x)[0])
        mae = M["honest_chronological_split"]["mae"]

        st.markdown(
            f"""<div class="result">
                  <div class="lbl">Estimated GLD ETF price</div>
                  <div class="val">${pred:,.2f}</div>
                  <div class="sub">≈ ${pred*10:,.0f}/oz implied spot gold (GLD ≈ 1/10 oz, before fees)
                  &nbsp;·&nbsp; typical error on held-out future data ±${mae:.2f}</div>
                </div>""",
            unsafe_allow_html=True,
        )
        st.write("")

        st.subheader("What the model actually uses")
        c1, c2 = st.columns([1, 1])
        with c1:
            imp = pd.DataFrame(
                {"Feature": list(bundle["feature_importances"].keys()),
                 "Importance": list(bundle["feature_importances"].values())}
            ).sort_values("Importance", ascending=False)
            st.bar_chart(imp.set_index("Feature"), color=GOLD)
        with c2:
            top = imp.iloc[0]
            st.markdown(
                f"**{top.Feature} alone drives {top.Importance*100:.0f}%** of the model's decisions.\n\n"
                "These are the forest's **real** feature importances — not hardcoded text, which is what "
                "the previous version of this app displayed under a *\"Model Insights\"* heading.\n\n"
                "Gold and silver are both precious metals that move together **on the same day**. So this "
                "is an interpolation between correlated assets, not a forecast. If you already know today's "
                "silver price, you could just look up today's gold price."
            )

# ================================================================ CASE STUDY
with tab_study:
    st.subheader("The finding")
    st.markdown(
        "The standard version of this project reports **R² ≈ 0.99** and calls it a success. "
        "That number is an artifact of **temporal leakage**. Same model, same features, same data — "
        "only the train/test split changes:"
    )
    st.write("")

    c1, c2, c3 = st.columns(3)
    with c1:
        card("bad", "Random split (the usual tutorial)", f"{M['naive_random_split']['r2']:.3f}",
             "Looks excellent. Leaks future information into training.")
    with c2:
        card("bad", "Chronological split (honest)", f"{M['honest_chronological_split']['r2']:.3f}",
             "Negative — <b>worse than predicting the average price every day.</b>")
    with c3:
        card("good", "&quot;Tomorrow = today&quot; baseline", f"{M['baseline_persistence']['r2']:.3f}",
             "One line of code. <b>Beats the machine learning model outright.</b>")

    st.write("")
    show_chart("leakage_comparison.png", "Same model, same features — only the evaluation changed.")

    st.divider()
    st.subheader("Why leakage happens here")
    st.markdown(
        "These are **daily observations of correlated assets**. Monday and Tuesday look nearly identical. "
        "A random split drops Monday in training and Tuesday in testing, so the model is looking up an "
        "answer it has already memorised — it never has to generalise.\n\n"
        "A **chronological split** — train on the past, test on the future — is the only honest evaluation "
        "for time-ordered data."
    )

    st.subheader("And why the honest model fails so badly")
    a, b = st.columns([1, 1])
    with a:
        st.markdown(
            """
The held-out future period is **out of distribution**:

| | Train | Test |
|---|---|---|
| **SPX range** | 677 – 2131 | **2001 – 2873** |

The test period sits almost entirely **above** anything the model saw in training.
Random Forests **cannot extrapolate** — they only average values from leaves they
already built. Faced with an unseen regime the model flatlines, so R² goes negative.

This is also why the Estimate tab refuses out-of-range inputs.
"""
        )
    with b:
        show_chart("predictions_vs_actual.png", "The RF (red) flatlines. The trivial baseline (green) tracks reality.")

    st.divider()
    st.subheader("So can gold actually be forecast?")
    fr = M["next_day_return_forecast"]
    d1, d2, d3 = st.columns(3)
    with d1:
        card("bad", "R² — next-day return", f"{fr['r2']:.3f}", "Essentially no predictive signal.")
    with d2:
        card("bad", "Directional accuracy", f"{fr['directional_accuracy']*100:.1f}%", "A coin flip is 50%.")
    with d3:
        card("good", "The honest conclusion", "≈ chance",
             "Which is exactly what the efficient-market literature predicts.")

    st.write("")
    st.markdown(
        "Reframed properly — predict **tomorrow's return** from **today's** returns — performance is barely "
        "distinguishable from chance. That is not a bug in this model; it is the expected result. "
        "**Saying so is more valuable than reporting a 0.99 that means nothing.**"
    )

    st.divider()
    st.subheader("Feature importances")
    show_chart("feature_importance.png", "SLV (silver) dominates — same-day correlation, not forecasting.")

    st.caption(
        "Data: 2,290 daily observations, Jan 2008 – May 2018 (Kaggle gold price dataset). "
        "Full methodology in `train.py`; all numbers reproducible via `metrics.json`."
    )
