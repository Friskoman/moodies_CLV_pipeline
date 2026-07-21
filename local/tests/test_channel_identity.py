"""Tests for two-grain channel identity bridge."""
from shared.channel_schema import Channel
from shared.channel_identity import (
    ACQUISITION_CODE_TO_NAME,
    SOURCE_NAME_TO_CHANNEL,
    map_ga4_display,
    map_shopify_source_name,
    marketing_to_display,
)


def test_acquisition_bucket_names_match_forecast_codes():
    assert set(ACQUISITION_CODE_TO_NAME.values()) == set(SOURCE_NAME_TO_CHANNEL.values())


def test_map_shopify_source_name():
    assert map_shopify_source_name("web") == "Unknown/Direct"
    assert map_shopify_source_name("shopify_draft_order") == "Draft Order"
    assert map_shopify_source_name("unknown_xyz") == "Unknown/Direct"


def test_marketing_display_dutch():
    assert marketing_to_display(Channel.ORGANIC_SEARCH) == "Organische zoekmachine"
    assert marketing_to_display(Channel.EMAIL) == "E-mail (Klaviyo)"


def test_map_ga4_display_paid_google():
    label = map_ga4_display("google", "cpc")
    assert label == "Google Ads"
