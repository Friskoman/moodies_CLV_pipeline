import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


# ── Cell 1: Imports ────────────────────────────────────────────────────────
@app.cell
def _():
    import json
    import random
    import time
    from pathlib import Path
    from urllib.parse import quote, urlencode
    import pandas as pd
    import requests
    return json, pd, quote, random, requests, time, urlencode, Path


# ── Cell 2: Credentials & global variables ────────────────────────────────
@app.cell
def _(Path, json, requests):
    _API_KEYS_DIR = Path(__file__).resolve().parents[2] / "data" / "API_keys"
    with open(_API_KEYS_DIR / "Klaviyo_private-api-key.json") as _f:
        ACCESS_TOKEN = json.load(_f)["API_key"]

    BASE_URL = "https://a.klaviyo.com/api"
    HEADERS = {
        "Authorization": f"Klaviyo-API-Key {ACCESS_TOKEN}",
        "revision": "2026-04-15",
        "accept": "application/vnd.api+json",
        "Content-Type": "application/json",
    }

    # Reduced from 0.15s — parallel threads self-regulate via 429 backoff
    INTER_PAGE_DELAY = 0.05

    CHECKPOINT_FILE = Path(__file__).resolve().parent / "klaviyo_checkpoint.json"

    TARGET_METRICS = {
        "Opened Email",
        "Clicked Email",
        "Bounced Email",
        "Unsubscribed",
        "Marked Email as Spam",
    }

    # Shared session: reuses TCP connections across all paginated requests
    SESSION = requests.Session()
    SESSION.headers.update(HEADERS)

    return (
        ACCESS_TOKEN, BASE_URL, CHECKPOINT_FILE, HEADERS,
        INTER_PAGE_DELAY, SESSION, TARGET_METRICS,
    )


# ── Cell 3: Functions ──────────────────────────────────────────────────────
@app.cell
def _(
    BASE_URL, CHECKPOINT_FILE, INTER_PAGE_DELAY, SESSION, TARGET_METRICS,
    json, pd, quote, random, time, urlencode,
):
    def _qs(**params):
        return urlencode(
            {k: v for k, v in params.items() if v is not None},
            quote_via=quote,
            safe="[],'()$",
        )

    def _request(method, url, body=None):
        max_retries = 8
        for attempt in range(max_retries):
            try:
                resp = SESSION.request(method, url, json=body, timeout=30)
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", "2"))
                    sleep_time  = retry_after + random.uniform(0.5, 1.5) * (2 ** attempt)
                    print(f"⚠️  Rate limited (attempt {attempt + 1}/{max_retries}). Sleeping {sleep_time:.1f}s")
                    time.sleep(sleep_time)
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                sleep_time = random.uniform(1, 2) * (2 ** attempt)
                print(f"⚠️  Network error (attempt {attempt + 1}/{max_retries}): {e}. Sleeping {sleep_time:.1f}s")
                time.sleep(sleep_time)
        raise Exception("Max retries exceeded")

    def _load_checkpoint():
        if CHECKPOINT_FILE.exists():
            return json.loads(CHECKPOINT_FILE.read_text())
        return {}

    def _save_checkpoint(data):
        CHECKPOINT_FILE.write_text(json.dumps(data, indent=2))
        print(f"✅ Checkpoint saved → {CHECKPOINT_FILE.name}")

    def get_campaigns(since_date="2026-03-01"):
        """Return {campaign_id: campaign_name} for sent email campaigns."""
        campaign_filter = "equals(messages.channel,'email')"
        url = f"{BASE_URL}/campaigns?{_qs(filter=campaign_filter)}"
        campaigns = []
        while url:
            data = _request("GET", url)
            campaigns.extend(data.get("data", []))
            url = data.get("links", {}).get("next")
            time.sleep(INTER_PAGE_DELAY)

        result = {}
        for campaign in campaigns:
            attrs     = campaign.get("attributes", {})
            send_time = attrs.get("send_time") or attrs.get("scheduled_at") or ""
            if send_time[:10] < since_date:
                continue
            result[campaign["id"]] = attrs.get("name")
        return result

    def get_email_metric_ids():
        """Return {metric_name: metric_id} for email engagement metrics."""
        url   = f"{BASE_URL}/metrics"
        found = {}
        while url:
            data = _request("GET", url)
            for metric in data.get("data", []):
                name = metric["attributes"].get("name")
                if name in TARGET_METRICS:
                    found[name] = metric["id"]
            url = data.get("links", {}).get("next")
            time.sleep(INTER_PAGE_DELAY)
        return found

    def get_profiles(max_pages=None):
        """Page through Klaviyo profiles and return a DataFrame of profile attributes."""
        url      = f"{BASE_URL}/profiles?{_qs(**{'page[size]': 100})}"
        profiles = []
        page     = 0
        while url:
            if max_pages is not None and page >= max_pages:
                print(f"  [profiles] stopped at page limit ({max_pages})")
                break
            data = _request("GET", url)
            for p in data.get("data", []):
                attrs = p.get("attributes", {})
                profiles.append({
                    "profile_id": p.get("id"),
                    "email": attrs.get("email"),
                    "created": attrs.get("created"),
                    **{k: v for k, v in attrs.items() if k not in ("email", "created")},
                })
            url  = data.get("links", {}).get("next")
            page += 1
            time.sleep(INTER_PAGE_DELAY)
        return pd.DataFrame(profiles)

    def get_events_for_metric(metric_id, metric_name, since_date="2026-03-01", max_pages=None):
        """Fetch one metric's events with profile emails sideloaded."""
        # Checkpoint stores full ISO timestamps like "2026-05-12T09:27:09+00:00".
        # Normalise to "Z" suffix; plain dates get T00:00:00Z appended.
        _since_dt = since_date.replace("+00:00", "Z") if "T" in since_date else f"{since_date}T00:00:00Z"
        filter_str = (
            f"and(equals(metric_id,'{metric_id}'),"
            f"greater-than(datetime,{_since_dt}))"
        )
        url = f"{BASE_URL}/events?{_qs(**{
            'filter': filter_str,
            'include': 'profile',
            'fields[event]': 'datetime,event_properties',
            'fields[profile]': 'email',
            'page[size]': 100,
            'sort': '-datetime',
        })}"

        events = []
        page   = 0

        while url:
            if max_pages is not None and page >= max_pages:
                print(f"  [{metric_name}] stopped at page limit ({max_pages})")
                break

            data = _request("GET", url)

            profile_email = {
                profile["id"]: profile["attributes"].get("email")
                for profile in data.get("included", [])
                if profile.get("type") == "profile"
            }

            for event in data.get("data", []):
                attrs      = event.get("attributes", {})
                props      = attrs.get("event_properties", {})
                profile_id = (
                    event.get("relationships", {})
                    .get("profile", {})
                    .get("data", {})
                    .get("id")
                )
                events.append({
                    "email"           : profile_email.get(profile_id),
                    "campaign_send_id": props.get("$message"),
                    "campaign_name"   : props.get("Campaign Name"),
                    "metric"          : metric_name,
                    "timestamp"       : attrs.get("datetime"),
                })

            url  = data.get("links", {}).get("next")
            page += 1

            if page % 20 == 0:
                print(f"  [{metric_name}] page {page} — {len(events)} events so far")

            time.sleep(INTER_PAGE_DELAY)

        return events

    def run_klaviyo_pipeline(since_date="2026-03-01", max_pages=None, full_reload=False):
        """Fetch Klaviyo email engagement events and return a per-email DataFrame."""
        checkpoint = {} if full_reload else _load_checkpoint()

        if full_reload:
            print(f"🔄 Full reload from {since_date}")
        elif checkpoint:
            print("📌 Incremental load from checkpoint")
        else:
            print(f"📌 No checkpoint — full load from {since_date}")

        if max_pages is not None:
            print(f"⚡ Sample mode: max {max_pages} pages (~{max_pages * 100} events) per metric")

        print("\n📋 Fetching campaigns...")
        campaign_map = get_campaigns(since_date)
        print(f"✅ {len(campaign_map)} campaigns found")

        print("\n📐 Fetching email metric IDs...")
        metric_ids = get_email_metric_ids()
        print(f"✅ Metrics: {list(metric_ids.keys())}")

        all_events     = []
        new_checkpoint = {}

        for metric_name, metric_id in metric_ids.items():
            since = checkpoint.get(metric_name, since_date)
            print(f"\n📥 Fetching events: {metric_name} (since {since[:10]})...")
            evts = get_events_for_metric(metric_id, metric_name, since, max_pages=max_pages)
            print(f"   → {len(evts)} events")
            all_events.extend(evts)

            timestamps = [e["timestamp"] for e in evts if e["timestamp"]]
            if timestamps:
                new_checkpoint[metric_name] = max(timestamps)
            elif metric_name in checkpoint:
                new_checkpoint[metric_name] = checkpoint[metric_name]

        print("\n📋 Fetching profiles...")
        df_profiles = get_profiles(max_pages=max_pages)
        print(f"✅ {len(df_profiles):,} profiles fetched")

        print("\n🔗 Building per-email engagement table...")
        df = pd.DataFrame(all_events)
        if df.empty:
            print("⚠️ No Klaviyo events were returned")
            return df_profiles, pd.DataFrame(), df_profiles

        df     = df.dropna(subset=["email", "campaign_send_id"])
        df_agg = (
            df.groupby(["email", "campaign_send_id", "campaign_name", "metric"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        df_agg.columns.name = None
        df_agg = df_agg.rename(columns={
            "Opened Email"      : "opens",
            "Clicked Email"     : "clicks",
            "Bounced Email"     : "bounces",
            "Unsubscribed"      : "unsubscribes",
            "Marked Email as Spam": "spam_complaints",
        })

        print(f"✅ {len(df_agg):,} rows — {df_agg['email'].nunique():,} unique emails")

        metric_cols = [c for c in df_agg.columns if c not in ("email", "campaign_send_id", "campaign_name")]
        if metric_cols:
            df_email_metrics = df_agg.groupby("email")[metric_cols].sum().reset_index()
        else:
            df_email_metrics = pd.DataFrame({"email": df_agg["email"].unique()})

        df_merged = df_profiles.merge(df_email_metrics, on="email", how="left")

        from pathlib import Path as _Path
        out_dir = _Path(__file__).resolve().parents[2] / "data"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            df_profiles.to_json(out_dir / "klaviyo_profiles.json", orient="records", indent=2, date_format="iso")
            df_agg.to_json(out_dir / "klaviyo_events.json",   orient="records", indent=2, date_format="iso")
            df_merged.to_json(out_dir / "klaviyo_combined.json", orient="records", indent=2, date_format="iso")
            print(f"✅ Saved profiles/events/combined JSON to {out_dir.name}")
        except Exception as e:
            print(f"⚠️ Failed to save JSON: {e}")

        if max_pages is None:
            _save_checkpoint(new_checkpoint)
        else:
            print("⚡ Sample mode — checkpoint not updated")

        return df_profiles, df_agg, df_merged

    return (run_klaviyo_pipeline,)


# ── Cell 4: Main ───────────────────────────────────────────────────────────
@app.cell
def _(run_klaviyo_pipeline):
    MAX_PAGES   = None
    FULL_RELOAD = True

    print("=== Loading Klaviyo data ===")
    df_profiles, df_agg, df_merged = run_klaviyo_pipeline(
        since_date="2026-03-01",
        max_pages=MAX_PAGES,
        full_reload=FULL_RELOAD,
    )
    print(f"  profiles: {len(df_profiles):,} rows — events: {len(df_agg):,} rows — combined: {len(df_merged):,} rows")
    return df_agg, df_merged, df_profiles


@app.cell
def _(df_merged):
    ((df_merged.isna().sum() / len(df_merged)) * 100)
    return


@app.cell
def _(df_merged):
    df_merged
    return


@app.cell
def _():
    return


# ── Module-level setup ─────────────────────────────────────────────────────
# Credentials and session are loaded HERE (at import time, same __file__
# resolution as Cell 2) so `from Klaviyo_API_load import run_klaviyo_pipeline`
# carries the correct API key into feature_enrichment.py.

import json as _json_ml
import random as _random_ml
import time as _time_ml
from pathlib import Path as _Path_ml
from urllib.parse import quote as _quote_ml, urlencode as _urlencode_ml
import pandas as _pd_ml
import requests as _requests_ml

_API_KEYS_DIR_ML = _Path_ml(__file__).resolve().parents[2] / "data" / "API_keys"
with open(_API_KEYS_DIR_ML / "Klaviyo_private-api-key.json") as _f_ml:
    _ACCESS_TOKEN_ML = _json_ml.load(_f_ml)["API_key"]

_BASE_URL_ML        = "https://a.klaviyo.com/api"
_INTER_PAGE_DELAY_ML = 0.05
_CHECKPOINT_FILE_ML = _Path_ml(__file__).resolve().parent / "klaviyo_checkpoint.json"
_TARGET_METRICS_ML  = {
    "Opened Email", "Clicked Email", "Bounced Email",
    "Unsubscribed", "Marked Email as Spam",
}
_SESSION_ML = _requests_ml.Session()
_SESSION_ML.headers.update({
    "Authorization": f"Klaviyo-API-Key {_ACCESS_TOKEN_ML}",
    "revision": "2026-04-15",
    "accept": "application/vnd.api+json",
    "Content-Type": "application/json",
})


def run_klaviyo_pipeline(since_date="2026-03-01", max_pages=None, full_reload=False):
    """Fetch Klaviyo email engagement events and return (df_profiles, df_agg, df_merged)."""

    def _qs(**params):
        return _urlencode_ml(
            {k: v for k, v in params.items() if v is not None},
            quote_via=_quote_ml,
            safe="[],'()$",
        )

    def _request(method, url, body=None):
        for attempt in range(8):
            try:
                resp = _SESSION_ML.request(method, url, json=body, timeout=30)
                if resp.status_code == 429:
                    sleep_time = int(resp.headers.get("Retry-After", "2")) + _random_ml.uniform(0.5, 1.5) * (2 ** attempt)
                    print(f"⚠️  Rate limited (attempt {attempt + 1}/8). Sleeping {sleep_time:.1f}s")
                    _time_ml.sleep(sleep_time)
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                sleep_time = _random_ml.uniform(1, 2) * (2 ** attempt)
                print(f"⚠️  Network error (attempt {attempt + 1}/8): {e}. Sleeping {sleep_time:.1f}s")
                _time_ml.sleep(sleep_time)
        raise Exception("Max retries exceeded")

    def _load_checkpoint():
        if _CHECKPOINT_FILE_ML.exists():
            return _json_ml.loads(_CHECKPOINT_FILE_ML.read_text())
        return {}

    def _save_checkpoint(data):
        _CHECKPOINT_FILE_ML.write_text(_json_ml.dumps(data, indent=2))
        print(f"✅ Checkpoint saved → {_CHECKPOINT_FILE_ML.name}")

    def _get_campaigns(sd):
        _campaign_filter = "equals(messages.channel,'email')"
        url = f"{_BASE_URL_ML}/campaigns?{_qs(filter=_campaign_filter)}"
        campaigns = []
        while url:
            data = _request("GET", url)
            campaigns.extend(data.get("data", []))
            url = data.get("links", {}).get("next")
            _time_ml.sleep(_INTER_PAGE_DELAY_ML)
        result = {}
        for campaign in campaigns:
            attrs     = campaign.get("attributes", {})
            send_time = attrs.get("send_time") or attrs.get("scheduled_at") or ""
            if send_time[:10] < sd:
                continue
            result[campaign["id"]] = attrs.get("name")
        return result

    def _get_metric_ids():
        url   = f"{_BASE_URL_ML}/metrics"
        found = {}
        while url:
            data = _request("GET", url)
            for metric in data.get("data", []):
                name = metric["attributes"].get("name")
                if name in _TARGET_METRICS_ML:
                    found[name] = metric["id"]
            url = data.get("links", {}).get("next")
            _time_ml.sleep(_INTER_PAGE_DELAY_ML)
        return found

    def _get_profiles(mp):
        url      = f"{_BASE_URL_ML}/profiles?{_qs(**{'page[size]': 100})}"
        profiles = []
        page     = 0
        while url:
            if mp is not None and page >= mp:
                break
            data = _request("GET", url)
            for p in data.get("data", []):
                attrs = p.get("attributes", {})
                profiles.append({
                    "profile_id": p.get("id"),
                    "email": attrs.get("email"),
                    "created": attrs.get("created"),
                    **{k: v for k, v in attrs.items() if k not in ("email", "created")},
                })
            url  = data.get("links", {}).get("next")
            page += 1
            _time_ml.sleep(_INTER_PAGE_DELAY_ML)
        return _pd_ml.DataFrame(profiles)

    def _get_events(metric_id, metric_name, since, mp):
        # Checkpoint timestamps are full ISO ("2026-05-12T09:27:09+00:00").
        # Normalise to "Z" so the filter is valid; plain dates get T00:00:00Z.
        since_dt = since.replace("+00:00", "Z") if "T" in since else f"{since}T00:00:00Z"
        filter_str = (
            f"and(equals(metric_id,'{metric_id}'),"
            f"greater-than(datetime,{since_dt}))"
        )
        _event_params = _qs(**{
            'filter': filter_str,
            'include': 'profile',
            'fields[event]': 'datetime,event_properties',
            'fields[profile]': 'email',
            'page[size]': 100,
            'sort': '-datetime',
        })
        url    = f"{_BASE_URL_ML}/events?{_event_params}"
        events = []
        page   = 0
        while url:
            if mp is not None and page >= mp:
                break
            data = _request("GET", url)
            profile_email = {
                p["id"]: p["attributes"].get("email")
                for p in data.get("included", [])
                if p.get("type") == "profile"
            }
            for event in data.get("data", []):
                attrs      = event.get("attributes", {})
                props      = attrs.get("event_properties", {})
                profile_id = (
                    event.get("relationships", {})
                    .get("profile", {}).get("data", {}).get("id")
                )
                events.append({
                    "email"           : profile_email.get(profile_id),
                    "campaign_send_id": props.get("$message"),
                    "campaign_name"   : props.get("Campaign Name"),
                    "metric"          : metric_name,
                    "timestamp"       : attrs.get("datetime"),
                })
            url  = data.get("links", {}).get("next")
            page += 1
            if page % 20 == 0:
                print(f"  [{metric_name}] page {page} — {len(events)} events so far")
            _time_ml.sleep(_INTER_PAGE_DELAY_ML)
        return events

    # ── Pipeline logic ─────────────────────────────────────────────────────
    checkpoint = {} if full_reload else _load_checkpoint()
    if full_reload:
        print(f"🔄 Full reload from {since_date}")
    elif checkpoint:
        print("📌 Incremental load from checkpoint")
    else:
        print(f"📌 No checkpoint — full load from {since_date}")
    if max_pages is not None:
        print(f"⚡ Sample mode: max {max_pages} pages per metric")

    print("\n📋 Fetching campaigns...")
    campaign_map = _get_campaigns(since_date)
    print(f"✅ {len(campaign_map)} campaigns found")

    print("\n📐 Fetching email metric IDs...")
    metric_ids = _get_metric_ids()
    print(f"✅ Metrics: {list(metric_ids.keys())}")

    all_events     = []
    new_checkpoint = {}
    for metric_name, metric_id in metric_ids.items():
        since = checkpoint.get(metric_name, since_date)
        print(f"\n📥 Fetching events: {metric_name} (since {since[:10]})...")
        evts = _get_events(metric_id, metric_name, since, max_pages)
        print(f"   → {len(evts)} events")
        all_events.extend(evts)
        timestamps = [e["timestamp"] for e in evts if e["timestamp"]]
        if timestamps:
            new_checkpoint[metric_name] = max(timestamps)
        elif metric_name in checkpoint:
            new_checkpoint[metric_name] = checkpoint[metric_name]

    print("\n📋 Fetching profiles...")
    df_profiles = _get_profiles(max_pages)
    print(f"✅ {len(df_profiles):,} profiles fetched")

    print("\n🔗 Building per-email engagement table...")
    df = _pd_ml.DataFrame(all_events)
    if df.empty:
        print("⚠️ No Klaviyo events were returned")
        return df_profiles, _pd_ml.DataFrame(), df_profiles

    df     = df.dropna(subset=["email", "campaign_send_id"])
    df_agg = (
        df.groupby(["email", "campaign_send_id", "campaign_name", "metric"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    df_agg.columns.name = None
    df_agg = df_agg.rename(columns={
        "Opened Email"        : "opens",
        "Clicked Email"       : "clicks",
        "Bounced Email"       : "bounces",
        "Unsubscribed"        : "unsubscribes",
        "Marked Email as Spam": "spam_complaints",
    })
    print(f"✅ {len(df_agg):,} rows — {df_agg['email'].nunique():,} unique emails")

    metric_cols = [c for c in df_agg.columns if c not in ("email", "campaign_send_id", "campaign_name")]
    if metric_cols:
        df_email_metrics = df_agg.groupby("email")[metric_cols].sum().reset_index()
    else:
        df_email_metrics = _pd_ml.DataFrame({"email": df_agg["email"].unique()})

    df_merged = df_profiles.merge(df_email_metrics, on="email", how="left")

    out_dir = _Path_ml(__file__).resolve().parents[2] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        df_profiles.to_json(out_dir / "klaviyo_profiles.json", orient="records", indent=2, date_format="iso")
        df_agg.to_json(out_dir / "klaviyo_events.json",        orient="records", indent=2, date_format="iso")
        df_merged.to_json(out_dir / "klaviyo_combined.json",   orient="records", indent=2, date_format="iso")
        print(f"✅ Saved profiles/events/combined JSON to {out_dir.name}")
    except Exception as e:
        print(f"⚠️ Failed to save JSON: {e}")

    if max_pages is None:
        _save_checkpoint(new_checkpoint)
    else:
        print("⚡ Sample mode — checkpoint not updated")

    return df_profiles, df_agg, df_merged


if __name__ == "__main__":
    app.run()
