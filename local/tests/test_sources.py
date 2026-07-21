"""Tests for shared/sources.py — BQ vs parquet dispatch and inference registry."""
from pathlib import Path

import pandas as pd
import pytest

from shared import sources


@pytest.fixture(autouse=True)
def _reset_sources(monkeypatch):
    sources.clear()
    monkeypatch.delenv("DASH_SOURCE", raising=False)
    yield
    sources.clear()


def test_inference_scores_absent_without_mem_registry(monkeypatch):
    monkeypatch.setenv("DASH_SOURCE", "bq")
    cache = Path("/tmp/moodies_test_cache")
    for name in (
        "clv_scores.parquet",
        "ml_clv_rf.parquet",
        "ml_clv_xgboost.parquet",
        "ml_feature_matrix.parquet",
    ):
        assert not sources.exists(cache, name)


def test_inference_scores_present_after_set_frame(monkeypatch):
    monkeypatch.setenv("DASH_SOURCE", "bq")
    cache = Path("/tmp/moodies_test_cache")
    frame = pd.DataFrame({"clv_2w": [1.0]}, index=pd.Index(["1"], name="customer_id"))
    sources.set_frame("clv_scores.parquet", frame)
    assert sources.exists(cache, "clv_scores.parquet")
    out = sources.read(cache, "clv_scores.parquet")
    assert out.loc["1", "clv_2w"] == 1.0


def test_read_inference_score_without_mem_raises(monkeypatch):
    monkeypatch.setenv("DASH_SOURCE", "bq")
    with pytest.raises(FileNotFoundError, match="in-memory registry"):
        sources.read(Path("/tmp"), "clv_scores.parquet")


def test_partial_inference_no_stale_clv_for_forecast_check(monkeypatch):
    """ML in registry but BG/NBD missing — clv_scores must not appear available."""
    monkeypatch.setenv("DASH_SOURCE", "bq")
    cache = Path("/tmp/moodies_test_cache")
    sources.set_frame("ml_clv_rf.parquet", pd.DataFrame({"predicted_revenue_12m": [10.0]}))
    assert sources.exists(cache, "ml_clv_rf.parquet")
    assert not sources.exists(cache, "clv_scores.parquet")


def test_raw_shopify_still_loads_from_bq_loader(monkeypatch):
    monkeypatch.setenv("DASH_SOURCE", "bq")
    monkeypatch.setitem(
        sources._BQ_LOADERS,
        "orders",
        lambda: pd.DataFrame({"order_id": ["99"], "customer_id": ["1"]}),
    )
    df = sources.read(Path("/tmp"), "orders.parquet")
    assert df.iloc[0]["order_id"] == "99"


def test_local_mode_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("DASH_SOURCE", raising=False)
    path = tmp_path / "orders.parquet"
    pd.DataFrame({"order_id": ["local"]}).to_parquet(path, index=False)
    assert sources.exists(tmp_path, "orders.parquet")
    df = sources.read(tmp_path, "orders.parquet")
    assert df.iloc[0]["order_id"] == "local"
