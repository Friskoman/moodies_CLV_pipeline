"""channel_schema.py — the ONE canonical, typed channel model for Moodies.

Every data source (GA4 source/medium, Shopify source_name, Triple Whale channel
names) maps into the same ``Channel`` enum and the same typed per-channel frame.
This is the single source of truth for channel identity — no channel string
literals are duplicated across modules; import ``Channel`` instead.

Public API
----------
Channel                 -- canonical channel StrEnum (the only channel vocabulary)
CHANNEL_VALUES          -- ordered list of canonical channel strings
CHANNEL_DTYPE           -- pandas CategoricalDtype over CHANNEL_VALUES (the key type)
METRIC_COLUMNS          -- the typed metric columns shared by every source frame
ChannelMetrics          -- typed single-row record (dataclass)
map_ga4(source, medium) -> Channel
map_shopify_source_name(source_name) -> Channel
map_tw_channel(tw_channel) -> Channel
to_canonical_frame(records, *) -> pd.DataFrame   (channel-indexed, typed)
validate_channel_frame(df)                        (raises on schema/dtype drift)
assert_frames_aligned(a, b)                        (raises on column/dtype/key drift)

Design contract (what "all data made equal with type" means here)
-----------------------------------------------------------------
* Channel identity lives in exactly one place: ``Channel``.
* Unmapped raw values resolve to the documented fallback ``Channel.DIRECT``
  ("Direct / Unknown") — never silently dropped.
* Every source frame has the SAME columns (``METRIC_COLUMNS``), the SAME dtypes
  (float64 metrics, categorical channel key), and the SAME channel key set
  (all of ``CHANNEL_VALUES``). ``validate_channel_frame`` enforces this loudly.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import pandas as pd
from pandas.api.types import CategoricalDtype


class Channel(StrEnum):
    """Canonical marketing-channel vocabulary (alias: MarketingChannel)."""

    GOOGLE_ADS = "Google Ads"
    META_ADS = "Meta Ads"
    TIKTOK_ADS = "TikTok Ads"
    SNAPCHAT_ADS = "Snapchat Ads"
    PINTEREST_ADS = "Pinterest Ads"
    OTHER_PAID = "Other Paid"
    EMAIL = "Email"
    SMS = "SMS"
    ORGANIC_SEARCH = "Organic Search"
    SOCIAL = "Social"
    REFERRAL = "Referral"
    IMPORT_MIGRATION = "Import/Migration"
    DRAFT_ORDER = "Draft Order"
    DIRECT = "Direct/Unknown"  # documented fallback for unmapped raw values


MarketingChannel = Channel  # two-grain alias — see shared/channel_identity.py

#: Ordered canonical channel strings — the categorical key set every frame shares.
CHANNEL_VALUES: list[str] = [c.value for c in Channel]

#: The channel key dtype. Identical categories across sources by construction.
CHANNEL_DTYPE: CategoricalDtype = CategoricalDtype(categories=CHANNEL_VALUES, ordered=True)

#: The typed metric columns every per-channel source frame must carry.
METRIC_COLUMNS: list[str] = ["sessions", "orders", "revenue"]

#: Fallback used by every mapper when a raw value is unknown/empty.
FALLBACK_CHANNEL: Channel = Channel.DIRECT


@dataclass(frozen=True)
class ChannelMetrics:
    """Typed single per-channel record (one row of a normalized source frame)."""

    channel: Channel
    sessions: float = 0.0
    orders: float = 0.0
    revenue: float = 0.0


# ── Mappers: every source → Channel ────────────────────────────────────────


def _norm(value: object) -> str:
    """Lowercase/strip a GA4 or TW string; NaN/None/non-strings → empty."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value).strip().lower()


def map_ga4(source: str | None, medium: str | None) -> Channel:
    """Map a GA4 ``(traffic_source.source, traffic_source.medium)`` pair to Channel.

    Unknown/empty/`(direct)`/`(none)` → ``Channel.DIRECT`` (documented fallback).
    """
    s = _norm(source)
    m = _norm(medium)

    # Email / SMS first — medium is the strongest signal
    if "klaviyo" in s or m in ("email", "e-mail"):
        return Channel.EMAIL
    if m == "sms" or "sms" in s:
        return Channel.SMS

    paid = m in ("cpc", "ppc", "paid", "paidsearch", "paid-search", "paid_search", "display", "cpm")
    if paid:
        if any(k in s for k in ("google", "bing", "ecosia", "yahoo", "gads")):
            return Channel.GOOGLE_ADS
        if any(k in s for k in ("facebook", "instagram", "meta", "fb", "ig", "l.facebook")):
            return Channel.META_ADS
        if "tiktok" in s:
            return Channel.TIKTOK_ADS
        if "snap" in s:
            return Channel.SNAPCHAT_ADS
        if "pinterest" in s:
            return Channel.PINTEREST_ADS
        return Channel.OTHER_PAID

    if m == "organic":
        return Channel.ORGANIC_SEARCH
    if m in ("social", "social-network", "social network", "social-media"):
        return Channel.SOCIAL
    if m == "referral":
        if any(k in s for k in ("facebook", "instagram", "linktr", "ig", "tiktok", "pinterest")):
            return Channel.SOCIAL
        return Channel.REFERRAL

    return FALLBACK_CHANNEL


#: Raw Shopify ``source_name`` → Channel. Mirrors feature_enrichment's three
#: structural buckets, expressed in the canonical vocabulary.
_SHOPIFY_SOURCE_NAME = {
    "web": Channel.DIRECT,
    "matrixify app": Channel.IMPORT_MIGRATION,
    "shopify_draft_order": Channel.DRAFT_ORDER,
    "251087257601": Channel.DIRECT,
}


def map_shopify_source_name(source_name: str | None) -> Channel:
    """Map a raw Shopify ``source_name`` to Channel. Unknown → ``Channel.DIRECT``."""
    return _SHOPIFY_SOURCE_NAME.get(_norm(source_name), FALLBACK_CHANNEL)


#: Raw Triple Whale channel id/name → Channel. Keys are TW's documented filters
#: (google, meta, tiktok, snapchat, pinterest, email, sms, organic, direct,
#: referral) plus common aliases.
_TW_CHANNEL = {
    "google": Channel.GOOGLE_ADS,
    "google-ads": Channel.GOOGLE_ADS,
    "googleads": Channel.GOOGLE_ADS,
    "adwords": Channel.GOOGLE_ADS,
    "meta": Channel.META_ADS,
    "facebook": Channel.META_ADS,
    "facebook-ads": Channel.META_ADS,
    "instagram": Channel.META_ADS,
    "fb": Channel.META_ADS,
    "tiktok": Channel.TIKTOK_ADS,
    "tiktok-ads": Channel.TIKTOK_ADS,
    "snapchat": Channel.SNAPCHAT_ADS,
    "snap": Channel.SNAPCHAT_ADS,
    "pinterest": Channel.PINTEREST_ADS,
    "email": Channel.EMAIL,
    "klaviyo": Channel.EMAIL,
    "sms": Channel.SMS,
    "organic": Channel.ORGANIC_SEARCH,
    "organic-search": Channel.ORGANIC_SEARCH,
    "social": Channel.SOCIAL,
    "organic-social": Channel.SOCIAL,
    "referral": Channel.REFERRAL,
    "direct": Channel.DIRECT,
}


def map_tw_channel(tw_channel: str | None) -> Channel:
    """Map a raw Triple Whale channel id/name to Channel. Unknown → ``Channel.DIRECT``."""
    return _TW_CHANNEL.get(_norm(tw_channel), FALLBACK_CHANNEL)


# ── Typed frame construction + validation ──────────────────────────────────


def empty_channel_frame() -> pd.DataFrame:
    """A fully-typed, all-zero per-channel frame (every canonical channel present)."""
    df = pd.DataFrame(
        0.0,
        index=pd.CategoricalIndex(CHANNEL_VALUES, dtype=CHANNEL_DTYPE, name="channel"),
        columns=METRIC_COLUMNS,
        dtype="float64",
    )
    return df


def to_canonical_frame(records: "list[ChannelMetrics] | pd.DataFrame") -> pd.DataFrame:
    """Build the typed per-channel frame from records, keyed by canonical channel.

    Accepts a list of ``ChannelMetrics`` or a DataFrame with a ``channel`` column
    (Channel/str) plus any of ``METRIC_COLUMNS``. The result ALWAYS has:
      * a CategoricalIndex named "channel" with categories == CHANNEL_VALUES,
      * exactly METRIC_COLUMNS as float64 columns,
      * every canonical channel present (missing → 0.0), values summed per channel.
    """
    if isinstance(records, pd.DataFrame):
        raw = records.copy()
        if "channel" not in raw.columns:
            raise ValueError("DataFrame input must have a 'channel' column")
        raw["channel"] = raw["channel"].map(lambda c: str(c.value) if isinstance(c, Channel) else str(c))
        for col in METRIC_COLUMNS:
            if col not in raw.columns:
                raw[col] = 0.0
            raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0.0).astype("float64")
        agg = raw.groupby("channel", as_index=True)[METRIC_COLUMNS].sum()
    else:
        rows = [
            {
                "channel": str(r.channel.value),
                **{c: float(getattr(r, c)) for c in METRIC_COLUMNS},
            }
            for r in records
        ]
        agg = (
            pd.DataFrame(rows, columns=["channel", *METRIC_COLUMNS])
            .groupby("channel", as_index=True)[METRIC_COLUMNS]
            .sum()
        )

    out = empty_channel_frame()
    # Only keep rows whose channel is a known canonical value; align + add.
    known = agg.index.intersection(CHANNEL_VALUES)
    out.loc[known, METRIC_COLUMNS] = (
        out.loc[known, METRIC_COLUMNS].to_numpy() + agg.loc[known, METRIC_COLUMNS].to_numpy()
    )
    out = out.astype({c: "float64" for c in METRIC_COLUMNS})
    return out


def validate_channel_frame(df: pd.DataFrame, *, name: str = "frame") -> None:
    """Assert ``df`` matches the canonical typed contract. Raises ValueError loudly."""
    if df.index.name != "channel":
        raise ValueError(f"{name}: index must be named 'channel' (got {df.index.name!r})")
    if not isinstance(df.index.dtype, CategoricalDtype):
        raise ValueError(f"{name}: channel index must be categorical (got {df.index.dtype})")
    cats = list(df.index.dtype.categories)
    if cats != CHANNEL_VALUES:
        raise ValueError(
            f"{name}: channel categories must equal CHANNEL_VALUES "
            f"(missing={set(CHANNEL_VALUES) - set(cats)}, extra={set(cats) - set(CHANNEL_VALUES)})"
        )
    if list(df.columns) != METRIC_COLUMNS:
        raise ValueError(f"{name}: columns must be {METRIC_COLUMNS} (got {list(df.columns)})")
    for col in METRIC_COLUMNS:
        if str(df[col].dtype) != "float64":
            raise ValueError(f"{name}: column {col!r} must be float64 (got {df[col].dtype})")
    if not df.index.is_unique:
        raise ValueError(f"{name}: channel index must be unique")


def assert_frames_aligned(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Assert two source frames share identical columns, dtypes, and channel keys."""
    validate_channel_frame(a, name="ga4")
    validate_channel_frame(b, name="tw")
    if list(a.columns) != list(b.columns):
        raise ValueError(f"column mismatch: {list(a.columns)} != {list(b.columns)}")
    if [str(a[c].dtype) for c in a.columns] != [str(b[c].dtype) for c in b.columns]:
        raise ValueError("dtype mismatch between GA4 and Triple Whale frames")
    if list(a.index) != list(b.index):
        raise ValueError("channel key set mismatch between GA4 and Triple Whale frames")
    if list(a.index.dtype.categories) != list(b.index.dtype.categories):
        raise ValueError("channel categorical categories differ between frames")


__all__ = [
    "Channel",
    "CHANNEL_VALUES",
    "CHANNEL_DTYPE",
    "METRIC_COLUMNS",
    "FALLBACK_CHANNEL",
    "ChannelMetrics",
    "map_ga4",
    "map_shopify_source_name",
    "map_tw_channel",
    "empty_channel_frame",
    "to_canonical_frame",
    "validate_channel_frame",
    "assert_frames_aligned",
]
