"""Tests for shared/clv_inference.py — BQ-native CLV inference from pickled models.

Covers the train/serve-parity feature builder (categorical codebooks, imputation),
the RF/XGB prediction schema, the BG/NBD prediction schema, and the orchestrator's
output keys + graceful skip when bundles are absent.
"""
import numpy as np
import pandas as pd
import pytest

from shared import clv_inference as ci

SELECTED = [
    "recency_days", "frequency", "monetary", "avg_order_value", "has_returned",
    "days_to_second_purchase", "first_product_type", "acquisition_channel", "klav_opens",
]


@pytest.fixture
def encoders():
    return {
        # sorted: 'A' (65) < 'B' (66) < '__missing__' (underscore 95)
        "first_product_type_categories": ["A", "B", "__missing__"],
        "acquisition_channel_categories": ["Draft Order", "Import/Migration", "Unknown/Direct"],
        "medians": {"klav_opens": 5.0, "recency_days": 100.0, "monetary": 50.0,
                    "avg_order_value": 50.0, "frequency": 1.0},
    }


@pytest.fixture
def raw_shopify():
    """Three customers: repeat buyer (web/A), one-timer (draft/B), one-timer (web/missing)."""
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    orders = pd.DataFrame(
        {
            "customer_id": ["gid://shopify/Customer/1", "gid://shopify/Customer/1",
                            "gid://shopify/Customer/2", "gid://shopify/Customer/3"],
            "order_id": ["gid://shopify/Order/11", "gid://shopify/Order/12",
                         "gid://shopify/Order/21", "gid://shopify/Order/31"],
            "order_created_at": [t0, t0 + pd.Timedelta(days=30),
                                 t0 + pd.Timedelta(days=5), t0 + pd.Timedelta(days=10)],
            "order_cancelled_at": [pd.NaT, pd.NaT, pd.NaT, pd.NaT],
            "total_price": [100.0, 60.0, 40.0, 25.0],
            "total_refunded": [0.0, 0.0, 0.0, 0.0],
            "total_discounts": [0.0, 0.0, 0.0, 0.0],
            "return_status": ["NO_RETURN", "NO_RETURN", "NO_RETURN", "NO_RETURN"],
            "source_name": ["web", "web", "shopify_draft_order", "web"],
        }
    )
    customers = pd.DataFrame(
        {
            "customer_id": ["1", "2", "3"],
            "email": ["a@x.com", "b@x.com", "c@x.com"],
            "email_marketing_state": ["SUBSCRIBED", "NOT_SUBSCRIBED", "SUBSCRIBED"],
            "country_code": ["NL", "NL", "BE"],
        }
    )
    line_items = pd.DataFrame(
        {
            "order_id": ["11", "12", "21"],  # order 31 has no line item → product_type NaN
            "product_type": ["A", "A", "B"],
        }
    )
    return orders, customers, line_items


def test_build_inference_matrix_encoding(raw_shopify, encoders):
    orders, customers, line_items = raw_shopify
    klav = pd.DataFrame({"email": ["a@x.com"], "klav_opens": [10.0]})
    as_of = pd.Timestamp("2024-06-01", tz="UTC")

    m = ci.build_inference_matrix(
        orders, customers, line_items, encoders,
        selected_features=SELECTED, df_klaviyo=klav, as_of=as_of,
    )

    assert list(m.index) == ["1", "2", "3"]
    assert set(SELECTED).issubset(m.columns)

    # acquisition_channel codes: web→Unknown/Direct(2), draft→Draft Order(0)
    assert m.loc["1", "acquisition_channel"] == 2
    assert m.loc["2", "acquisition_channel"] == 0
    assert m.loc["3", "acquisition_channel"] == 2

    # first_product_type codes: A→0, B→1, missing→__missing__(2)
    assert m.loc["1", "first_product_type"] == 0
    assert m.loc["2", "first_product_type"] == 1
    assert m.loc["3", "first_product_type"] == 2

    # frequency: customer 1 has 2 active orders
    assert m.loc["1", "frequency"] == 2
    assert m.loc["2", "frequency"] == 1

    # days_to_second_purchase: repeat buyer 30 days; one-timers → -1 sentinel
    assert m.loc["1", "days_to_second_purchase"] == 30
    assert m.loc["2", "days_to_second_purchase"] == -1
    assert m.loc["3", "days_to_second_purchase"] == -1

    # klav_opens: matched customer keeps 10; unmatched filled with persisted median 5
    assert m.loc["1", "klav_opens"] == 10.0
    assert m.loc["2", "klav_opens"] == 5.0
    assert m.loc["3", "klav_opens"] == 5.0

    # no NaN remains in the selected feature block
    assert not m[SELECTED].isna().any().any()


def test_build_inference_matrix_klaviyo_absent_uses_median(raw_shopify, encoders):
    orders, customers, line_items = raw_shopify
    m = ci.build_inference_matrix(
        orders, customers, line_items, encoders,
        selected_features=SELECTED, df_klaviyo=None,
    )
    # Everyone gets the persisted klav_opens median when no Klaviyo data at all.
    assert (m["klav_opens"] == 5.0).all()


def _tiny_matrix(n=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.Index([str(i) for i in range(n)], name="customer_id")
    df = pd.DataFrame(
        {
            "recency_days": rng.integers(0, 400, n).astype(float),
            "frequency": rng.integers(1, 6, n).astype(float),
            "monetary": rng.uniform(10, 500, n),
            "avg_order_value": rng.uniform(10, 200, n),
            "has_returned": rng.integers(0, 2, n),
            "days_to_second_purchase": rng.integers(-1, 300, n).astype(float),
            "first_product_type": rng.integers(0, 5, n),
            "acquisition_channel": rng.integers(0, 3, n),
            "klav_opens": rng.uniform(0, 20, n),
        },
        index=idx,
    )
    return df


def test_predict_ml_rf_schema():
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    m = _tiny_matrix()
    y_rev = m["monetary"] * 2
    y_tier = pd.cut(y_rev, bins=[-1, 200, 600, 1e9], labels=["Low", "Medium", "High"]).astype(str)
    reg = RandomForestRegressor(n_estimators=10, random_state=0).fit(m[SELECTED], y_rev)
    cls = RandomForestClassifier(n_estimators=10, random_state=0).fit(m[SELECTED], y_tier)
    bundle = {"model_reg": reg, "model_cls": cls, "selected_features": SELECTED,
              "tier_classes": list(cls.classes_)}

    out = ci.predict_ml(m, bundle)
    assert out.index.name == "customer_id"
    assert list(out.columns) == [
        "predicted_revenue_12m", "predicted_clv_tier",
        "clv_tier_proba_high", "clv_tier_proba_medium", "clv_tier_proba_low", "is_test",
    ]
    assert (out["predicted_revenue_12m"] >= 0).all()
    assert set(out["predicted_clv_tier"].unique()).issubset({"High", "Medium", "Low"})
    proba_sum = out[["clv_tier_proba_high", "clv_tier_proba_medium", "clv_tier_proba_low"]].sum(axis=1)
    assert np.allclose(proba_sum, 1.0, atol=1e-6)
    assert (~out["is_test"]).all()


def test_predict_ml_xgb_label_encoder():
    xgb = pytest.importorskip("xgboost")
    from sklearn.preprocessing import LabelEncoder

    m = _tiny_matrix(seed=1)
    y_rev = m["monetary"] * 2
    y_tier = pd.cut(y_rev, bins=[-1, 200, 600, 1e9], labels=["Low", "Medium", "High"]).astype(str)
    le = LabelEncoder()
    y_enc = le.fit_transform(y_tier)
    reg = xgb.XGBRegressor(n_estimators=10, max_depth=3, random_state=0).fit(m[SELECTED], y_rev)
    cls = xgb.XGBClassifier(n_estimators=10, max_depth=3, objective="multi:softprob",
                            num_class=len(le.classes_), random_state=0).fit(m[SELECTED], y_enc)
    bundle = {"model_reg": reg, "model_cls": cls, "selected_features": SELECTED,
              "tier_classes": list(le.classes_), "label_encoder": le}

    out = ci.predict_ml(m, bundle)
    # Labels decoded back to strings via the persisted LabelEncoder.
    assert set(out["predicted_clv_tier"].unique()).issubset({"High", "Medium", "Low"})
    proba_sum = out[["clv_tier_proba_high", "clv_tier_proba_medium", "clv_tier_proba_low"]].sum(axis=1)
    assert np.allclose(proba_sum, 1.0, atol=1e-5)


def _bgnbd_bundle():
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import summary_data_from_transaction_data

    rng = np.random.default_rng(3)
    rows = []
    start = pd.Timestamp("2022-01-01", tz="UTC")
    for c in range(80):
        n = int(rng.integers(1, 5))
        for _ in range(n):
            day = int(rng.integers(0, 700))
            rows.append((str(c), start + pd.Timedelta(days=day), float(rng.uniform(20, 150))))
    tx = pd.DataFrame(rows, columns=["customer_id", "order_created_at", "monetary_value"])
    obs = pd.Timestamp("2024-01-01", tz="UTC")
    summ = summary_data_from_transaction_data(
        tx, "customer_id", "order_created_at", "monetary_value",
        observation_period_end=obs, freq="W",
    )
    bgf = BetaGeoFitter(penalizer_coef=0.01).fit(summ["frequency"], summ["recency"], summ["T"])
    rep = summ[(summ["frequency"] > 0) & (summ["monetary_value"] > 0)]
    ggf = GammaGammaFitter(penalizer_coef=0.01).fit(rep["frequency"], rep["monetary_value"])
    return {
        "bgf": bgf, "ggf": ggf, "global_median_aov": float(rep["monetary_value"].median()),
        "margin_rate": 0.40, "weekly_discount_rate": (1.01) ** (1 / 4.345) - 1,
        "horizon_12m_weeks": 52, "t_2week": 2, "t_1month": 4.3482,
    }


def _bgnbd_orders():
    rng = np.random.default_rng(4)
    rows = []
    start = pd.Timestamp("2022-06-01", tz="UTC")
    for c in range(50):
        n = int(rng.integers(1, 4))
        for k in range(n):
            day = int(rng.integers(0, 600))
            rows.append((
                f"gid://shopify/Customer/{c}", f"gid://shopify/Order/{c}_{k}",
                start + pd.Timedelta(days=day), pd.NaT,
                float(rng.uniform(20, 150)), 0.0,
            ))
    return pd.DataFrame(
        rows,
        columns=["customer_id", "order_id", "order_created_at",
                 "order_cancelled_at", "total_price", "total_refunded"],
    )


def test_predict_bgnbd_schema():
    bundle = _bgnbd_bundle()
    orders = _bgnbd_orders()
    out = ci.predict_bgnbd(orders, bundle, as_of=pd.Timestamp("2024-06-01", tz="UTC"))

    assert out.index.name == "customer_id"
    assert set(["clv_2w", "clv_1m", "clv_12m", "p_alive", "predicted_avg_order_value"]) == set(out.columns)
    # No NaN in any horizon/probability column.
    assert not out[["clv_2w", "clv_1m", "clv_12m", "p_alive"]].isna().any().any()
    assert out["p_alive"].between(0, 1).all()
    assert (out[["clv_2w", "clv_1m", "clv_12m"]] >= 0).all().all()
    # customer_id GID prefixes stripped to bare numerics.
    assert out.index.str.isnumeric().all()


def test_predict_bgnbd_params_only_bundle():
    """Params-only bundle format (GCS export) must work without full fitter pickles."""
    full = _bgnbd_bundle()
    params_bundle = {
        "bgf_params": full["bgf"].params_.to_dict(),
        "ggf_params": full["ggf"].params_.to_dict(),
        "bgf_penalizer": 0.01,
        "ggf_penalizer": 0.01,
        "global_median_aov": full["global_median_aov"],
        "margin_rate": full["margin_rate"],
        "weekly_discount_rate": full["weekly_discount_rate"],
        "horizon_12m_weeks": full["horizon_12m_weeks"],
        "t_2week": full["t_2week"],
        "t_1month": full["t_1month"],
    }
    orders = _bgnbd_orders()
    out = ci.predict_bgnbd(orders, params_bundle, as_of=pd.Timestamp("2024-06-01", tz="UTC"))
    assert not out[["clv_2w", "clv_1m", "clv_12m", "p_alive"]].isna().any().any()
    assert (out[["clv_2w", "clv_1m", "clv_12m"]] >= 0).all().all()


def test_run_clv_inference_keys_and_registration(raw_shopify, encoders, monkeypatch):
    orders, customers, line_items = raw_shopify
    m = _tiny_matrix()  # reuse to build a real RF bundle quickly
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    y_rev = m["monetary"] * 2
    y_tier = pd.cut(y_rev, bins=[-1, 200, 600, 1e9], labels=["Low", "Medium", "High"]).astype(str)
    rf_bundle = {
        "model_reg": RandomForestRegressor(n_estimators=8, random_state=0).fit(m[SELECTED], y_rev),
        "model_cls": RandomForestClassifier(n_estimators=8, random_state=0).fit(m[SELECTED], y_tier),
        "selected_features": SELECTED,
        "tier_classes": ["High", "Low", "Medium"],
    }
    bundles = {"rf": rf_bundle, "encoders": encoders}

    out = ci.run_clv_inference(orders, customers, line_items, bundles)
    assert "ml_feature_matrix.parquet" in out
    assert "ml_clv_rf.parquet" in out
    assert "clv_scores.parquet" not in out  # no bgnbd bundle supplied
    assert "ml_clv_xgboost.parquet" not in out  # no xgb bundle supplied


def test_run_clv_inference_empty_bundles():
    out = ci.run_clv_inference(pd.DataFrame(), pd.DataFrame(), None, {})
    assert out == {}
