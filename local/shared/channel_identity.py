"""Two-grain channel identity: acquisition buckets vs marketing channels.

Acquisition buckets (3 Shopify source_name values) feed the CLV channel forecast.
Marketing channels (14 GA4/TW values) feed dashboard attribution and completeness validation.
"""
from __future__ import annotations

from enum import StrEnum

# Re-export marketing channel types from the canonical schema module.
from shared.channel_schema import (  # noqa: F401
    CHANNEL_DTYPE,
    CHANNEL_VALUES,
    METRIC_COLUMNS,
    Channel,
    ChannelMetrics,
    FALLBACK_CHANNEL,
    map_ga4,
    map_tw_channel,
    to_canonical_frame,
    validate_channel_frame,
    assert_frames_aligned,
)

MarketingChannel = Channel  # explicit alias for two-grain documentation


class AcquisitionBucket(StrEnum):
    """Coarse Shopify source_name classification for CLV forecast."""

    DRAFT_ORDER = "Draft Order"
    IMPORT_MIGRATION = "Import/Migration"
    UNKNOWN_DIRECT = "Unknown/Direct"


# int8 codes assigned alphabetically by pandas Categorical — verified 2026-06-01
ACQUISITION_CODE_TO_NAME: dict[int, str] = {
    0: AcquisitionBucket.DRAFT_ORDER.value,
    1: AcquisitionBucket.IMPORT_MIGRATION.value,
    2: AcquisitionBucket.UNKNOWN_DIRECT.value,
}

SOURCE_NAME_TO_ACQUISITION: dict[str, str] = {
    "web": AcquisitionBucket.UNKNOWN_DIRECT.value,
    "Matrixify App": AcquisitionBucket.IMPORT_MIGRATION.value,
    "251087257601": AcquisitionBucket.UNKNOWN_DIRECT.value,
    "shopify_draft_order": AcquisitionBucket.DRAFT_ORDER.value,
}

# Backward-compatible alias used across channel/ and pipeline
SOURCE_NAME_TO_CHANNEL = SOURCE_NAME_TO_ACQUISITION


def map_shopify_source_name(source_name: str | None) -> str:
    """Map raw Shopify source_name → acquisition bucket name string."""
    key = (source_name or "").strip()
    lowered = key.lower()
    for raw, bucket in SOURCE_NAME_TO_ACQUISITION.items():
        if raw.lower() == lowered:
            return bucket
    return AcquisitionBucket.UNKNOWN_DIRECT.value


# Dutch display labels for marketing channels (UI only — never parquet keys)
_MARKETING_DISPLAY_NL: dict[str, str] = {
    Channel.GOOGLE_ADS.value: "Google Ads",
    Channel.META_ADS.value: "Meta Ads",
    Channel.TIKTOK_ADS.value: "TikTok Ads",
    Channel.SNAPCHAT_ADS.value: "Snapchat Ads",
    Channel.PINTEREST_ADS.value: "Pinterest Ads",
    Channel.OTHER_PAID.value: "Overig betaald",
    Channel.EMAIL.value: "E-mail (Klaviyo)",
    Channel.SMS.value: "SMS",
    Channel.ORGANIC_SEARCH.value: "Organische zoekmachine",
    Channel.SOCIAL.value: "Social",
    Channel.REFERRAL.value: "Referral",
    Channel.IMPORT_MIGRATION.value: "Import/Migratie",
    Channel.DRAFT_ORDER.value: "Draft Order",
    Channel.DIRECT.value: "Direct / Onbekend",
}


def marketing_to_display(channel: Channel | str, *, locale: str = "nl") -> str:
    """Map canonical marketing channel → locale display label."""
    value = channel.value if isinstance(channel, Channel) else str(channel)
    if locale == "nl":
        return _MARKETING_DISPLAY_NL.get(value, value)
    return value


def map_ga4_display(source: str | None, medium: str | None, *, locale: str = "nl") -> str:
    """GA4 (source, medium) → display label for dashboard UI."""
    return marketing_to_display(map_ga4(source, medium), locale=locale)
