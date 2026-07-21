"""Triple Whale summary-page/get-data adapter shared HTTP and metric parsing."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from shared.paths import API_KEYS_DIR

TW_ENDPOINT = "https://api.triplewhale.com/api/v2/summary-page/get-data"
_TW_KEY_CANDIDATES = (
    API_KEYS_DIR / "triple_whale_api.json",
    API_KEYS_DIR / "tripplewhale.json",
)
_TW_KEY_FIELDS = ("api_key", "API_KEY", "API_key", "key")
DEFAULT_SHOP_DOMAIN = os.environ.get("TW_SHOP_DOMAIN", "moodies-undies.myshopify.com")

# Known LTV metricIds from live API (metricName fallback for older mocks)
_LTV_METRIC_IDS = ("ltv", "customerLtv", "shopifyLtv", "blendedLtv")


def _load_tw_key_from_file(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None
    if isinstance(data, str):
        return data.strip() or None
    if isinstance(data, dict):
        for field in _TW_KEY_FIELDS:
            val = data.get(field)
            if val:
                return str(val).strip()
    return None


def resolve_tw_api_key(api_key: str | None = None) -> str | None:
    if api_key:
        return api_key
    env = os.environ.get("TW_API_KEY")
    if env:
        return env
    for path in _TW_KEY_CANDIDATES:
        if path.exists():
            key = _load_tw_key_from_file(path)
            if key:
                return key
    return None


def parse_tw_metrics_list(metrics_list: list) -> dict[str, float]:
    """Normalise TW summary metrics array → {metricId: value}."""
    out: dict[str, float] = {}
    for item in metrics_list:
        if not isinstance(item, dict):
            continue
        mid = item.get("metricId") or item.get("metricName") or item.get("id")
        if not mid:
            continue
        val = item.get("value")
        if val is None and isinstance(item.get("values"), dict):
            val = item["values"].get("current")
        if val is None:
            continue
        try:
            out[str(mid)] = float(val)
        except (TypeError, ValueError):
            continue
    return out


def extract_ltv(metrics: dict[str, float]) -> float | None:
    for key in _LTV_METRIC_IDS:
        if key in metrics:
            return metrics[key]
    return None


@dataclass(frozen=True)
class TWSummaryResponse:
    metrics: dict[str, float]
    status: str  # ok | unavailable | rate_limited:... | error:...


def fetch_tw_summary(
    *,
    shop_domain: str | None = None,
    period_days: int = 30,
    api_key: str | None = None,
    max_retries: int = 5,
    timeout: int = 20,
) -> TWSummaryResponse:
    """POST summary-page/get-data. Never raises — returns status in response."""
    import requests

    key = resolve_tw_api_key(api_key)
    if not key:
        return TWSummaryResponse(metrics={}, status="unavailable")

    domain = shop_domain or DEFAULT_SHOP_DOMAIN
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(days=period_days)
    payload = {
        "shopDomain": domain,
        "period": {"start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d")},
        "todayHour": 1,
    }

    try:
        for attempt in range(max_retries):
            resp = requests.post(
                TW_ENDPOINT,
                json=payload,
                headers={"x-api-key": key},
                timeout=timeout,
            )
            if resp.status_code == 429:
                if attempt < max_retries - 1:
                    time.sleep((2 ** attempt) + random.uniform(0, 1))
                    continue
                retry_after = resp.headers.get("Retry-After", "?")
                return TWSummaryResponse(metrics={}, status=f"rate_limited: retry_after={retry_after}s")
            resp.raise_for_status()
            body = resp.json()
            metrics_list = body.get("metrics", body.get("data", []))
            if isinstance(metrics_list, list):
                return TWSummaryResponse(metrics=parse_tw_metrics_list(metrics_list), status="ok")
            if isinstance(metrics_list, dict):
                parsed = {k: float(v) for k, v in metrics_list.items() if v is not None}
                return TWSummaryResponse(metrics=parsed, status="ok")
            return TWSummaryResponse(metrics={}, status="ok")
        return TWSummaryResponse(metrics={}, status="rate_limited: max_retries")
    except requests.exceptions.Timeout:
        return TWSummaryResponse(metrics={}, status="error: timeout")
    except requests.exceptions.ConnectionError:
        return TWSummaryResponse(metrics={}, status="error: connection_failed")
    except Exception as exc:  # noqa: BLE001
        return TWSummaryResponse(metrics={}, status=f"error: {exc}")
