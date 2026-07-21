import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import summary_data_from_transaction_data, calibration_and_holdout_data

    return (
        BetaGeoFitter,
        GammaGammaFitter,
        Path,
        calibration_and_holdout_data,
        np,
        pd,
        plt,
        summary_data_from_transaction_data,
    )


@app.cell
def _(Path):
    # ── Data source toggle ──────────────────────────────────────────────────────
    # "parquet"  -> load from local data/temp_data/orders.parquet
    # "bigquery" -> reserved for Cloud Run (not yet implemented)
    DATA_SOURCE   = "parquet"
    CACHE_DIR     = Path(__file__).resolve().parents[2] / "data" / "temp_data"

    # ── Backtesting window (matches project specification) ──────────────────────
    CALIBRATION_END = "2024-09-30"   # train  ≤ Q3 2024
    HOLDOUT_END     = "2026-01-01"   # test   Q4 2024 – Q4 2025

    # ── Model constants ─────────────────────────────────────────────────────────
    # All time units are WEEKS (freq="W") throughout this notebook.
    # Prediction horizons expressed in weeks:
    PREDICTION_HORIZON_12 = 52    # ≈ 12 months
    PREDICTION_HORIZON_24 = 104   # ≈ 24 months

    # NF-05: BG/NBD model is calibrated in weeks (freq="W") — verified at lines 112, 142, 270.
    # All calls to bgf.predict() and conditional_expected_number_of_purchases_up_to_time()
    # must pass t in weeks. T_1MONTH_HORIZON is 4.3482, not 4.0 — calendar month = 365.25/12/7 weeks.
    BGNBD_FREQ       = "W"      # time unit: weeks
    T_2WEEK_HORIZON  = 2        # t for 2-week prediction horizon (weeks)
    T_1MONTH_HORIZON = 4.3482   # t for 1-month prediction horizon (= 365.25 / 12 / 7 weeks)
    if __debug__:
        assert BGNBD_FREQ == "W"
        assert T_2WEEK_HORIZON == 2
        assert T_1MONTH_HORIZON == 4.3482
        assert abs(T_1MONTH_HORIZON - 365.25 / 12 / 7) < 0.0001
        assert abs(PREDICTION_HORIZON_12 / T_1MONTH_HORIZON - 12.0) < 0.1

    # Monthly discount rate converted to weekly equivalent:
    # 1% monthly → (1.01)^(1/4.345) - 1 ≈ 0.229% weekly
    MONTHLY_DISCOUNT_RATE = 0.01
    WEEKLY_DISCOUNT_RATE  = (1 + MONTHLY_DISCOUNT_RATE) ** (1 / 4.345) - 1

    # Assumed gross margin (Shopify has no cost data — flag clearly in output)
    MARGIN_RATE = 0.40
    return (
        CACHE_DIR,
        CALIBRATION_END,
        DATA_SOURCE,
        HOLDOUT_END,
        MARGIN_RATE,
        PREDICTION_HORIZON_12,
        PREDICTION_HORIZON_24,
        T_1MONTH_HORIZON,
        T_2WEEK_HORIZON,
        WEEKLY_DISCOUNT_RATE,
    )


@app.cell
def _(CACHE_DIR, DATA_SOURCE, HOLDOUT_END, pd):
    if DATA_SOURCE == "parquet":
        _df_raw = pd.read_parquet(CACHE_DIR / "orders.parquet")
    else:
        raise NotImplementedError("bigquery source not yet implemented for CLV notebook")

    # Filter cancelled orders (EPOCH sentinel = pd.Timestamp(0, tz="UTC"))
    _EPOCH = pd.Timestamp(0, tz="UTC")
    _df_raw["order_cancelled_at"] = pd.to_datetime(
        _df_raw["order_cancelled_at"].fillna(pd.Timestamp(0)), utc=True
    )
    _df_active = _df_raw[_df_raw["order_cancelled_at"] == _EPOCH].copy()

    # Ensure datetime is UTC
    _df_active["order_created_at"] = pd.to_datetime(
        _df_active["order_created_at"], utc=True
    )

    # Clamp observation to HOLDOUT_END for reproducibility
    _obs_end = pd.Timestamp(HOLDOUT_END, tz="UTC")
    _df_active = _df_active[_df_active["order_created_at"] <= _obs_end]

    # Monetary value per transaction (clamped >= 0)
    _df_active["monetary_value"] = (
        _df_active["total_price"] - _df_active["total_refunded"].fillna(0)
    ).clip(lower=0)

    df_transactions = _df_active[["customer_id", "order_created_at", "monetary_value"]].copy()
    df_transactions = df_transactions.dropna(subset=["customer_id"])

    print(f"Transactions loaded: {len(df_transactions):,} rows")
    print(f"Unique customers   : {df_transactions['customer_id'].nunique():,}")
    print(f"Date range         : {df_transactions['order_created_at'].min().date()} -> "
          f"{df_transactions['order_created_at'].max().date()}")
    return (df_transactions,)


@app.cell
def _(HOLDOUT_END, df_transactions, pd, summary_data_from_transaction_data):
    df_summary = summary_data_from_transaction_data(
        df_transactions,
        customer_id_col="customer_id",
        datetime_col="order_created_at",
        monetary_value_col="monetary_value",
        observation_period_end=pd.Timestamp(HOLDOUT_END, tz="UTC"),
        freq="W",
    )

    _one_time = (df_summary["frequency"] == 0).sum()
    _repeat   = (df_summary["frequency"] > 0).sum()

    print(f"Lifetimes summary: {len(df_summary):,} customers")
    print(f"  One-time buyers  (frequency=0): {_one_time:,}  ({_one_time/len(df_summary):.1%})")
    print(f"  Repeat buyers    (frequency>0): {_repeat:,}  ({_repeat/len(df_summary):.1%})")
    print(f"  Mean frequency   : {df_summary['frequency'].mean():.2f} repeat purchases")
    print(f"  Mean T (weeks)   : {df_summary['T'].mean():.1f}")
    print(f"  Mean recency (wk): {df_summary['recency'].mean():.1f}")
    return (df_summary,)


@app.cell
def _(
    CALIBRATION_END,
    HOLDOUT_END,
    calibration_and_holdout_data,
    df_transactions,
    pd,
):
    df_cal_holdout = calibration_and_holdout_data(
        df_transactions,
        customer_id_col="customer_id",
        datetime_col="order_created_at",
        calibration_period_end=pd.Timestamp(CALIBRATION_END, tz="UTC"),
        observation_period_end=pd.Timestamp(HOLDOUT_END, tz="UTC"),
        monetary_value_col="monetary_value",
        freq="W",
    )
    # df_cal_holdout columns:
    #   frequency_cal, recency_cal, T_cal, monetary_value_cal,
    #   frequency_holdout, duration_holdout

    print(f"Cal/holdout split")
    print(f"  Calibration end          : {CALIBRATION_END}")
    print(f"  Holdout end              : {HOLDOUT_END}")
    print(f"  Customers in split       : {len(df_cal_holdout):,}")
    print(f"  Mean cal frequency       : {df_cal_holdout['frequency_cal'].mean():.2f}")
    print(f"  Mean holdout frequency   : {df_cal_holdout['frequency_holdout'].mean():.2f}")
    print(f"  Mean holdout duration(wk): {df_cal_holdout['duration_holdout'].mean():.1f}")
    return (df_cal_holdout,)


@app.cell
def _(df_cal_holdout, np):
    _df = df_cal_holdout[df_cal_holdout["T_cal"] > 0].copy()

    # Linear rate extrapolation: cal_rate × holdout_duration
    _df["baseline_predicted"] = (
        _df["frequency_cal"] / _df["T_cal"]
    ) * _df["duration_holdout"]

    baseline_mae = float(
        np.mean(np.abs(_df["baseline_predicted"] - _df["frequency_holdout"]))
    )
    _pearson = float(np.corrcoef(_df["baseline_predicted"], _df["frequency_holdout"])[0, 1])

    print(f"=== Cohort Baseline ===")
    print(f"  Customers evaluated : {len(_df):,}")
    print(f"  MAE                 : {baseline_mae:.4f} purchases")
    print(f"  Pearson r           : {_pearson:.4f}")
    return (baseline_mae,)


@app.cell
def _(BetaGeoFitter, baseline_mae, df_cal_holdout, np):
    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(
        df_cal_holdout["frequency_cal"],
        df_cal_holdout["recency_cal"],
        df_cal_holdout["T_cal"],
    )

    # Predict expected purchases during holdout period
    _predicted = bgf.conditional_expected_number_of_purchases_up_to_time(
        df_cal_holdout["duration_holdout"],
        df_cal_holdout["frequency_cal"],
        df_cal_holdout["recency_cal"],
        df_cal_holdout["T_cal"],
    )
    _actual = df_cal_holdout["frequency_holdout"]

    bgnbd_mae = float(np.mean(np.abs(_predicted - _actual)))
    _pearson  = float(np.corrcoef(_predicted, _actual)[0, 1])
    _improvement = (baseline_mae - bgnbd_mae) / baseline_mae * 100

    print(f"=== BG/NBD Fit ===")
    print(f"  Model params: r={bgf.params_['r']:.4f}  alpha={bgf.params_['alpha']:.4f}  "
          f"a={bgf.params_['a']:.4f}  b={bgf.params_['b']:.4f}")
    print(f"  MAE         : {bgnbd_mae:.4f} purchases")
    print(f"  Pearson r   : {_pearson:.4f}")
    print(f"  vs baseline : {_improvement:+.1f}%  ({'better' if _improvement > 0 else 'worse'})")
    return bgf, bgnbd_mae


@app.cell
def _(GammaGammaFitter, df_summary, pd):
    # Gamma-Gamma requires repeat buyers only
    _repeat_mask = df_summary["frequency"] > 0
    _df_repeat   = df_summary[_repeat_mask].copy()

    # Drop rows where monetary_value is NaN or zero (lifetimes requirement)
    _df_repeat = _df_repeat[_df_repeat["monetary_value"] > 0].dropna(subset=["monetary_value"])

    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(_df_repeat["frequency"], _df_repeat["monetary_value"])

    # Predict avg order value for repeat buyers
    _predicted_values = ggf.conditional_expected_average_profit(
        _df_repeat["frequency"],
        _df_repeat["monetary_value"],
    )

    # Global median fallback for one-time buyers
    _global_median = float(_df_repeat["monetary_value"].median())

    # Build full predicted_avg_order_value series (all customers)
    predicted_avg_order_value = pd.Series(
        _global_median, index=df_summary.index, name="predicted_avg_order_value"
    )
    predicted_avg_order_value.update(_predicted_values.rename("predicted_avg_order_value"))

    print(f"=== Gamma-Gamma Fit ===")
    print(f"  Model params: p={ggf.params_['p']:.4f}  q={ggf.params_['q']:.4f}  "
          f"v={ggf.params_['v']:.4f}")
    print(f"  Fit on {len(_df_repeat):,} repeat buyers")
    print(f"  Global median fallback (one-time buyers): €{_global_median:.2f}")
    print(f"  Mean predicted avg order value: €{predicted_avg_order_value.mean():.2f}")
    return ggf, predicted_avg_order_value


@app.cell
def _(
    MARGIN_RATE,
    PREDICTION_HORIZON_12,
    PREDICTION_HORIZON_24,
    WEEKLY_DISCOUNT_RATE,
    bgf,
    df_summary,
    ggf,
    pd,
    predicted_avg_order_value,
):
    # Fill NaN monetary_value with per-customer Gamma-Gamma prediction
    # (customer_lifetime_value requires non-NaN monetary_value for all rows)
    _monetary_filled = df_summary["monetary_value"].fillna(predicted_avg_order_value)

    # 12-month CLV
    _clv_12m_raw = ggf.customer_lifetime_value(
        bgf,
        df_summary["frequency"],
        df_summary["recency"],
        df_summary["T"],
        _monetary_filled,
        time=PREDICTION_HORIZON_12,
        discount_rate=WEEKLY_DISCOUNT_RATE,
        freq="W",
    )

    # 24-month CLV
    _clv_24m_raw = ggf.customer_lifetime_value(
        bgf,
        df_summary["frequency"],
        df_summary["recency"],
        df_summary["T"],
        _monetary_filled,
        time=PREDICTION_HORIZON_24,
        discount_rate=WEEKLY_DISCOUNT_RATE,
        freq="W",
    )

    # Apply margin rate; clamp NaN and negative values to 0
    # (lifetimes returns NaN for log(0) edge cases and negative values for
    # near-zero purchase probability customers under discounting)
    _clv_12m = (_clv_12m_raw * MARGIN_RATE).fillna(0).clip(lower=0).rename("clv_12m")
    _clv_24m = (_clv_24m_raw * MARGIN_RATE).fillna(0).clip(lower=0).rename("clv_24m")

    # Expected purchases at each horizon (from BG/NBD alone)
    _exp_12m = bgf.conditional_expected_number_of_purchases_up_to_time(
        PREDICTION_HORIZON_12,
        df_summary["frequency"],
        df_summary["recency"],
        df_summary["T"],
    ).rename("expected_purchases_12m")
    _exp_24m = bgf.conditional_expected_number_of_purchases_up_to_time(
        PREDICTION_HORIZON_24,
        df_summary["frequency"],
        df_summary["recency"],
        df_summary["T"],
    ).rename("expected_purchases_24m")

    # Probability alive (using full history)
    # conditional_probability_alive returns a numpy.ndarray — wrap in Series
    _p_alive = pd.Series(
        bgf.conditional_probability_alive(
            df_summary["frequency"],
            df_summary["recency"],
            df_summary["T"],
        ),
        index=df_summary.index,
        name="p_alive",
    )

    df_clv = pd.concat(
        [_clv_12m, _clv_24m, _exp_12m, _exp_24m, _p_alive, predicted_avg_order_value],
        axis=1,
    )
    df_clv.index.name = "customer_id"

    print(f"CLV computed for {len(df_clv):,} customers")
    print(f"  NOTE: CLV values use assumed {MARGIN_RATE:.0%} gross margin — "
          f"replace with actual margin if available.")
    return (df_clv,)


@app.cell
def _(
    CACHE_DIR,
    DATA_SOURCE,
    MARGIN_RATE,
    T_1MONTH_HORIZON,
    T_2WEEK_HORIZON,
    bgf,
    df_clv,
    df_summary,
    pd,
    predicted_avg_order_value,
):
    # ── Short-horizon BG/NBD columns ─────────────────────────────────────────────
    # 2-week and 1-month expected purchases and CLV using BG/NBD only.
    # ML models (RF/XGBoost) predict 12m revenue tier — scaling them to 2 weeks
    # is a category error. BG/NBD is purpose-built for short-horizon purchase timing.
    _exp_2w = bgf.conditional_expected_number_of_purchases_up_to_time(
        T_2WEEK_HORIZON,
        df_summary["frequency"],
        df_summary["recency"],
        df_summary["T"],
    ).rename("expected_purchases_2w")

    _exp_1m = bgf.conditional_expected_number_of_purchases_up_to_time(
        T_1MONTH_HORIZON,
        df_summary["frequency"],
        df_summary["recency"],
        df_summary["T"],
    ).rename("expected_purchases_1m")

    _clv_2w = (_exp_2w * predicted_avg_order_value * MARGIN_RATE).clip(lower=0).rename("clv_2w")
    _clv_1m = (_exp_1m * predicted_avg_order_value * MARGIN_RATE).clip(lower=0).rename("clv_1m")

    df_clv_extended = pd.concat([df_clv, _exp_2w, _exp_1m, _clv_2w, _clv_1m], axis=1)

    print(f"=== Short-horizon CLV (BG/NBD) ===")
    print(f"  Median clv_2w : €{df_clv_extended['clv_2w'].median():.4f}")
    print(f"  Median clv_1m : €{df_clv_extended['clv_1m'].median():.4f}")

    if DATA_SOURCE in ("parquet", "api"):
        _out = CACHE_DIR / "clv_scores.parquet"
        df_clv_extended.to_parquet(_out)
        print(f"\nSaved -> {_out.name}  "
              f"({df_clv_extended.shape[0]:,} rows x {df_clv_extended.shape[1]} cols)")
    return (df_clv_extended,)


@app.cell
def _(baseline_mae, bgnbd_mae, df_clv, plt):
    _improvement = (baseline_mae - bgnbd_mae) / baseline_mae * 100

    print(f"=== Model Comparison ===")
    print(f"  Cohort baseline MAE : {baseline_mae:.4f} purchases")
    print(f"  BG/NBD MAE          : {bgnbd_mae:.4f} purchases  ({_improvement:+.1f}% vs baseline)")
    print(f"\n=== CLV Distribution (12-month) ===")
    print(f"  Median  : €{df_clv['clv_12m'].median():.2f}")
    print(f"  Mean    : €{df_clv['clv_12m'].mean():.2f}")
    print(f"  90th pct: €{df_clv['clv_12m'].quantile(0.90):.2f}")
    print(f"  Max     : €{df_clv['clv_12m'].max():.2f}")
    print(f"\n=== Top 10 Customers by 12m CLV ===")
    print(df_clv[["clv_12m", "clv_24m", "p_alive"]].nlargest(10, "clv_12m").to_string())

    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4))
    _clv_cap = df_clv["clv_12m"].clip(upper=df_clv["clv_12m"].quantile(0.99))
    _axes[0].hist(_clv_cap, bins=60, edgecolor="none", color="steelblue", alpha=0.8)
    _axes[0].set_xlabel("12-month CLV (€)")
    _axes[0].set_ylabel("Customers")
    _axes[0].set_title("CLV Distribution (12m, capped at 99th pct)")

    _axes[1].hist(df_clv["p_alive"], bins=40, edgecolor="none", color="seagreen", alpha=0.8)
    _axes[1].set_xlabel("P(alive)")
    _axes[1].set_ylabel("Customers")
    _axes[1].set_title("Probability Customer is Still Active")

    plt.tight_layout()
    fig_clv = _fig
    return


@app.cell
def _(MARGIN_RATE, df_clv_extended):
    # ── Validation ──────────────────────────────────────────────────────────────
    # NOTE: clv_scores.parquet is saved in the short-horizon cell above using
    # df_clv_extended (which includes clv_2w and clv_1m). This cell validates only.
    print("=== clv_scores Validation ===\n")

    print(f"[1] Shape: {df_clv_extended.shape[0]:,} rows x {df_clv_extended.shape[1]} columns")

    _positive = (df_clv_extended["clv_12m"] > 0).sum()
    print(f"[2] Customers with clv_12m > 0 : {_positive:,}  ({_positive / len(df_clv_extended):.1%})")

    _nan_cols = df_clv_extended.isna().sum()
    _nan_cols = _nan_cols[_nan_cols > 0]
    if _nan_cols.empty:
        print(f"[3] NaN check: PASS — no NaN values")
    else:
        print(f"[3] NaN check: PROBLEM — {_nan_cols.to_dict()}")

    _low_alive = (df_clv_extended["p_alive"] < 0.1).mean()
    if _low_alive > 0.80:
        print(f"[4] p_alive WARNING: {_low_alive:.1%} of customers have p_alive < 0.1 — "
              f"check data or model fit")
    else:
        print(f"[4] p_alive check: PASS — {_low_alive:.1%} below 0.1 threshold")

    print(f"\n[5] CLV summary (12m):")
    print(f"    Median   : €{df_clv_extended['clv_12m'].median():.2f}")
    print(f"    90th pct : €{df_clv_extended['clv_12m'].quantile(0.90):.2f}")
    print(f"\n[6] CLV summary (24m):")
    print(f"    Median   : €{df_clv_extended['clv_24m'].median():.2f}")
    print(f"    90th pct : €{df_clv_extended['clv_24m'].quantile(0.90):.2f}")
    print(f"\n[7] CLV summary (2w):")
    print(f"    Median   : €{df_clv_extended['clv_2w'].median():.4f}")
    print(f"\n[8] CLV summary (1m):")
    print(f"    Median   : €{df_clv_extended['clv_1m'].median():.4f}")

    print(f"\nNOTE: CLV values use assumed {MARGIN_RATE:.0%} gross margin — "
          f"replace with actual margin if available.")

    df_clv_scores = df_clv_extended
    return


@app.cell
def _(
    CACHE_DIR,
    MARGIN_RATE,
    PREDICTION_HORIZON_12,
    T_1MONTH_HORIZON,
    T_2WEEK_HORIZON,
    WEEKLY_DISCOUNT_RATE,
    bgf,
    df_summary,
    ggf,
):
    # ── Inference bundle for BQ-native cloud scoring ──────────────────────────
    # The cloud rebuilds the lifetimes summary from raw orders and calls these
    # fitted models (see shared/clv_inference.py) — CLV refreshes every run.
    import joblib as _joblib

    _repeat = df_summary[(df_summary["frequency"] > 0) & (df_summary["monetary_value"] > 0)]
    _global_median_aov = float(_repeat["monetary_value"].median())

    _bundle = {
        "bgf_params": bgf.params_.to_dict(),
        "ggf_params": ggf.params_.to_dict(),
        "bgf_penalizer": 0.01,
        "ggf_penalizer": 0.01,
        "global_median_aov": _global_median_aov,
        "margin_rate": MARGIN_RATE,
        "weekly_discount_rate": WEEKLY_DISCOUNT_RATE,
        "horizon_12m_weeks": PREDICTION_HORIZON_12,
        "t_2week": T_2WEEK_HORIZON,
        "t_1month": T_1MONTH_HORIZON,
    }
    _joblib.dump(_bundle, CACHE_DIR / "clv_bgnbd_bundle.pkl")
    print(f"Saved clv_bgnbd_bundle.pkl — global median AOV €{_global_median_aov:.2f}")
    return


if __name__ == "__main__":
    app.run()
