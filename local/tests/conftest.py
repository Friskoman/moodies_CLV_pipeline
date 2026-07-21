"""Shared pytest fixtures for channel aggregator and horizon scaler tests."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def df_spine_fixture():
    """Minimal 5-row feature matrix mirroring ml_feature_matrix.parquet schema.

    customer_id is the index (not a column), as in the real parquet.
    acquisition_channel uses the same value set as SOURCE_NAME_TO_CHANNEL produces.
    """
    index = pd.Index(["101", "102", "103", "104", "105"], name="customer_id")
    return pd.DataFrame(
        {
            "acquisition_channel": pd.Categorical(
                [
                    "Unknown/Direct",
                    "Unknown/Direct",
                    "Import/Migration",
                    "Unknown/Direct",
                    "Draft Order",
                ]
            ),
            "target_clv_tier": ["High", "Medium", "Low", "High", "Medium"],
        },
        index=index,
    )


@pytest.fixture
def df_clv_fixture():
    """Minimal 5-row BG/NBD CLV scores mirroring clv_scores.parquet schema.

    customer_id index uses GID strings (gid://shopify/Customer/NNN) to match the
    raw Shopify GID format present in the real parquet before GID stripping.
    Rows 104 and 105 have NaN for clv_2w and clv_1m to exercise the imputation path.
    """
    index = pd.Index(
        [
            "gid://shopify/Customer/101",
            "gid://shopify/Customer/102",
            "gid://shopify/Customer/103",
            "gid://shopify/Customer/104",
            "gid://shopify/Customer/105",
        ],
        name="customer_id",
    )
    return pd.DataFrame(
        {
            "clv_12m": np.array([120.0, 80.0, 40.0, 200.0, 60.0], dtype=np.float64),
            "clv_2w": np.array([2.5, 1.5, 0.8, np.nan, np.nan], dtype=np.float64),
            "clv_1m": np.array([10.0, 6.0, 3.2, np.nan, np.nan], dtype=np.float64),
            "expected_purchases_2w": np.array(
                [0.12, 0.08, 0.04, np.nan, np.nan], dtype=np.float64
            ),
            "expected_purchases_1m": np.array(
                [0.48, 0.32, 0.16, np.nan, np.nan], dtype=np.float64
            ),
        },
        index=index,
    )


@pytest.fixture
def df_rf_fixture():
    """Minimal 5-row Random Forest CLV predictions mirroring ml_clv_rf.parquet schema."""
    index = pd.Index(["101", "102", "103", "104", "105"], name="customer_id")
    return pd.DataFrame(
        {
            "predicted_revenue_12m": np.array(
                [120.0, 80.0, 40.0, 200.0, 60.0], dtype=np.float64
            ),
            "predicted_clv_tier": ["High", "Medium", "Low", "High", "Medium"],
            "is_test": [False, False, True, False, True],
        },
        index=index,
    )


@pytest.fixture
def df_xgb_fixture():
    """Minimal 5-row XGBoost CLV predictions mirroring ml_clv_xgboost.parquet schema."""
    index = pd.Index(["101", "102", "103", "104", "105"], name="customer_id")
    return pd.DataFrame(
        {
            "predicted_revenue_12m": np.array(
                [115.0, 85.0, 38.0, 195.0, 65.0], dtype=np.float64
            ),
        },
        index=index,
    )


# ---------------------------------------------------------------------------
# Phase 3 fixtures — confidence_calculator + new_customer_projector
# ---------------------------------------------------------------------------


@pytest.fixture
def df_channel_forecast_fixture():
    """Minimal Phase 2 channel_forecast (grain: acquisition_channel x rf_tier).

    Horizons are WIDE columns (clv_2w/clv_1m/clv_3m), not a horizon column.
    customer_count totals per channel drive the N-bracket:
        code 0 -> 350 (High), code 1 -> 40 (Low), code 2 -> 5 (suppress, N<30).
    MAPIE columns clv_3m_low/clv_3m_high satisfy low < clv_3m < high per row.
    """
    return pd.DataFrame(
        {
            "acquisition_channel": pd.Categorical(
                [0, 0, 0, 1, 1, 2], categories=[0, 1, 2]
            ),
            "rf_tier": ["High", "Medium", "Low", "High", "Low", "High"],
            "clv_2w": [200.0, 100.0, 50.0, 24.0, 16.0, 8.0],
            "clv_1m": [800.0, 400.0, 200.0, 96.0, 64.0, 32.0],
            "clv_3m": [2400.0, 1200.0, 600.0, 288.0, 192.0, 96.0],
            "clv_3m_low": [2000.0, 1000.0, 500.0, 240.0, 160.0, 80.0],
            "clv_3m_high": [2800.0, 1400.0, 700.0, 336.0, 224.0, 112.0],
            "customer_count": [200, 100, 50, 25, 15, 5],
        }
    )


@pytest.fixture
def per_customer_clv_fixture():
    """Per-customer clv frame mirroring the loader's injectable shape.

    customer_id is the INDEX (GID-stripped string form). Columns:
    acquisition_channel (int code) + clv_2w/clv_1m. Values are spread (not
    constant) so bootstrap p10/p90 are non-degenerate for the N>=30 channels
    (codes 0 and 1). Code 2 has only a few rows (it is suppressed anyway).
    """
    rng = np.random.default_rng(7)
    records = []
    for code, n_rows, base in [(0, 40, 5.0), (1, 35, 0.6), (2, 5, 0.2)]:
        for i in range(n_rows):
            clv_2w = float(max(0.0, base + rng.normal(0.0, base * 0.3)))
            records.append((f"{code}{i:03d}", code, clv_2w, clv_2w * 4.0))
    df = pd.DataFrame(
        records, columns=["customer_id", "acquisition_channel", "clv_2w", "clv_1m"]
    )
    return df.set_index("customer_id")


@pytest.fixture
def synthetic_orders_fixture(tmp_path):
    """Write a minimal orders.parquet and return its path.

    One GLM-eligible channel ("web" -> Unknown/Direct, 8 distinct months) and
    one exact-CI channel ("Matrixify App" -> Import/Migration, 3 months). Active
    orders use pd.NaT (NOT the epoch sentinel); a couple of cancelled orders
    (non-NaT order_cancelled_at) prove the active filter excludes them.
    """
    rows = []
    cid = 0
    web_months = pd.date_range("2023-01-01", periods=8, freq="MS", tz="UTC")
    web_counts = [2, 2, 3, 3, 4, 4, 5, 5]
    for month, k in zip(web_months, web_counts):
        for _ in range(k):
            rows.append(
                (f"gid://shopify/Customer/{cid}", month + pd.Timedelta(days=3),
                 "web", pd.NaT)
            )
            cid += 1
    mx_months = pd.date_range("2025-01-01", periods=3, freq="MS", tz="UTC")
    for month in mx_months:
        for _ in range(2):
            rows.append(
                (f"gid://shopify/Customer/{cid}", month + pd.Timedelta(days=5),
                 "Matrixify App", pd.NaT)
            )
            cid += 1
    # Cancelled orders — distinct customers, excluded by the .isna() active filter.
    for _ in range(2):
        rows.append(
            (f"gid://shopify/Customer/{cid}", web_months[0] + pd.Timedelta(days=1),
             "web", pd.Timestamp("2023-02-01", tz="UTC"))
        )
        cid += 1
    orders = pd.DataFrame(
        rows,
        columns=["customer_id", "order_created_at", "source_name", "order_cancelled_at"],
    )
    orders["order_created_at"] = pd.to_datetime(orders["order_created_at"], utc=True)
    path = tmp_path / "orders.parquet"
    orders.to_parquet(path, index=False)
    return path


@pytest.fixture
def synthetic_projector_fixture(tmp_path):
    """Write a minimal new_customer_projections.parquet and return its path.

    LONG schema (one row per channel_name x horizon) with the exact 7 columns
    the projector writes. channel_name values overlap df_channel_forecast_fixture's
    decoded names so the Plan 04 join produces non-null projection columns.
    """
    rows = []
    for ch in ("Draft Order", "Import/Migration", "Unknown/Direct"):
        for h in ("2w", "1m", "3m"):
            rows.append(
                {
                    "channel_name": ch,
                    "horizon": h,
                    "projected_new_customers": 10.0,
                    "ci_low": 5.0,
                    "ci_high": 15.0,
                    "trend_direction": "flat",
                    "trend_basis": "glm",
                }
            )
    df = pd.DataFrame(rows)
    path = tmp_path / "new_customer_projections.parquet"
    df.to_parquet(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Phase 5 helpers — tw_validator
# ---------------------------------------------------------------------------


def _make_forecast_df() -> pd.DataFrame:
    """Synthetic 3-row channel forecast frame for tw_validator tests."""
    return pd.DataFrame({
        "acquisition_channel": pd.Categorical([0, 1, 2], categories=[0, 1, 2]),
        "rf_tier": ["High", "Medium", "Low"],
        "clv_3m": [2400.0, 288.0, 96.0],
        "customer_count": [200, 25, 5],
        "channel_name": ["Draft Order", "Import/Migration", "Unknown/Direct"],
    })
