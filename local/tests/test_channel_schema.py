"""Tests for the canonical channel schema: mappers + typed-frame contract."""
import pandas as pd
import pytest

from shared.channel_schema import (
    CHANNEL_VALUES,
    METRIC_COLUMNS,
    Channel,
    ChannelMetrics,
    assert_frames_aligned,
    empty_channel_frame,
    map_ga4,
    map_shopify_source_name,
    map_tw_channel,
    to_canonical_frame,
    validate_channel_frame,
)


# ── Mapper: GA4 source/medium ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "source, medium, expected",
    [
        ("google", "cpc", Channel.GOOGLE_ADS),
        ("bing", "ppc", Channel.GOOGLE_ADS),
        ("facebook", "cpc", Channel.META_ADS),
        ("instagram", "paid", Channel.META_ADS),
        ("tiktok", "paid", Channel.TIKTOK_ADS),
        ("snapchat", "cpc", Channel.SNAPCHAT_ADS),
        ("pinterest", "cpc", Channel.PINTEREST_ADS),
        ("someadnet", "cpc", Channel.OTHER_PAID),
        ("klaviyo", "email", Channel.EMAIL),
        ("newsletter", "e-mail", Channel.EMAIL),
        ("anything", "sms", Channel.SMS),
        ("google", "organic", Channel.ORGANIC_SEARCH),
        ("facebook", "social", Channel.SOCIAL),
        ("instagram", "referral", Channel.SOCIAL),
        ("partnersite.com", "referral", Channel.REFERRAL),
        ("(direct)", "(none)", Channel.DIRECT),
        (None, None, Channel.DIRECT),
        ("", "", Channel.DIRECT),
        (float("nan"), float("nan"), Channel.DIRECT),
    ],
)
def test_map_ga4(source, medium, expected):
    assert map_ga4(source, medium) == expected


# ── Mapper: Shopify source_name ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "source_name, expected",
    [
        ("web", Channel.DIRECT),
        ("Matrixify App", Channel.IMPORT_MIGRATION),
        ("matrixify app", Channel.IMPORT_MIGRATION),
        ("shopify_draft_order", Channel.DRAFT_ORDER),
        ("251087257601", Channel.DIRECT),
        ("totally unknown source", Channel.DIRECT),
        (None, Channel.DIRECT),
    ],
)
def test_map_shopify_source_name(source_name, expected):
    assert map_shopify_source_name(source_name) == expected


# ── Mapper: Triple Whale channel ────────────────────────────────────────────


@pytest.mark.parametrize(
    "tw_channel, expected",
    [
        ("google", Channel.GOOGLE_ADS),
        ("meta", Channel.META_ADS),
        ("facebook", Channel.META_ADS),
        ("tiktok", Channel.TIKTOK_ADS),
        ("snapchat", Channel.SNAPCHAT_ADS),
        ("pinterest", Channel.PINTEREST_ADS),
        ("email", Channel.EMAIL),
        ("sms", Channel.SMS),
        ("organic", Channel.ORGANIC_SEARCH),
        ("referral", Channel.REFERRAL),
        ("direct", Channel.DIRECT),
        ("some-future-channel", Channel.DIRECT),
        (None, Channel.DIRECT),
    ],
)
def test_map_tw_channel(tw_channel, expected):
    assert map_tw_channel(tw_channel) == expected


def test_every_channel_value_is_unique_and_listed():
    assert len(CHANNEL_VALUES) == len(set(CHANNEL_VALUES))
    assert CHANNEL_VALUES == [c.value for c in Channel]


# ── Typed frame contract ─────────────────────────────────────────────────────


def test_to_canonical_frame_from_records_is_typed_and_complete():
    df = to_canonical_frame(
        [
            ChannelMetrics(Channel.GOOGLE_ADS, sessions=10, orders=4, revenue=400.0),
            ChannelMetrics(Channel.GOOGLE_ADS, sessions=5, orders=1, revenue=100.0),  # summed
            ChannelMetrics(Channel.EMAIL, sessions=2, orders=2, revenue=50.0),
        ]
    )
    validate_channel_frame(df)  # must not raise
    assert list(df.columns) == METRIC_COLUMNS
    assert list(df.index.astype(str)) == CHANNEL_VALUES  # every channel present
    assert df.loc[Channel.GOOGLE_ADS.value, "orders"] == 5.0  # 4 + 1 summed
    assert df.loc[Channel.DIRECT.value, "orders"] == 0.0      # missing → 0
    assert all(str(df[c].dtype) == "float64" for c in METRIC_COLUMNS)


def test_to_canonical_frame_from_dataframe_mixed_keys():
    raw = pd.DataFrame(
        {
            "channel": [Channel.META_ADS, "Organic Search", "Email"],
            "orders": [3, 7, 1],
            "revenue": [30.0, 70.0, 10.0],
        }
    )
    df = to_canonical_frame(raw)
    validate_channel_frame(df)
    assert df.loc[Channel.META_ADS.value, "orders"] == 3.0
    assert df.loc["Organic Search", "orders"] == 7.0
    assert df.loc["Email", "revenue"] == 10.0


def test_validate_channel_frame_rejects_object_dtype():
    df = empty_channel_frame()
    df["orders"] = df["orders"].astype(object)
    with pytest.raises(ValueError, match="float64"):
        validate_channel_frame(df)


def test_validate_channel_frame_rejects_wrong_columns():
    df = empty_channel_frame().drop(columns=["revenue"])
    with pytest.raises(ValueError, match="columns must be"):
        validate_channel_frame(df)


def test_validate_channel_frame_rejects_non_categorical_index():
    df = pd.DataFrame(0.0, index=range(3), columns=METRIC_COLUMNS, dtype="float64")
    with pytest.raises(ValueError):
        validate_channel_frame(df)


def test_assert_frames_aligned_passes_for_two_canonical_frames():
    a = to_canonical_frame([ChannelMetrics(Channel.GOOGLE_ADS, orders=1)])
    b = to_canonical_frame([ChannelMetrics(Channel.META_ADS, orders=2)])
    assert_frames_aligned(a, b)  # identical columns/dtypes/keys → must not raise


def test_assert_frames_aligned_fails_on_dtype_drift():
    a = to_canonical_frame([ChannelMetrics(Channel.GOOGLE_ADS, orders=1)])
    b = to_canonical_frame([ChannelMetrics(Channel.META_ADS, orders=2)])
    b["orders"] = b["orders"].astype(object)  # break type-equality
    with pytest.raises(ValueError):
        assert_frames_aligned(a, b)
