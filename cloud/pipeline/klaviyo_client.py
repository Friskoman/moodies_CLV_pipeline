import json
import random
import time
from pathlib import Path
from urllib.parse import quote, urlencode

import pandas as pd
import requests


class KlaviyoClient:
    """
    Fetches per-email engagement metrics from the Klaviyo REST API.

    Auth: api_key read from KLAVIYO_PRIVATE_KEY env var (Cloud Run) or
    passed directly. Falls back to data/API_keys/Klaviyo_private-api-key.json
    for local dev when api_key is empty — call from_local_key() for that path.
    """

    BASE_URL = "https://a.klaviyo.com/api"
    TARGET_METRICS = {
        "Opened Email",
        "Clicked Email",
        "Bounced Email",
        "Unsubscribed",
        "Marked Email as Spam",
    }
    INTER_PAGE_DELAY = 0.05

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError(
                "KLAVIYO_PRIVATE_KEY is empty. Set the env var in Cloud Run "
                "or use KlaviyoClient.from_local_key() for local dev."
            )
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Klaviyo-API-Key {api_key}",
            "revision": "2026-04-15",
            "accept": "application/vnd.api+json",
            "Content-Type": "application/json",
        })

    @classmethod
    def from_local_key(cls, key_path: str | None = None) -> "KlaviyoClient":
        """Load API key from local JSON file (local dev only)."""
        if key_path is None:
            key_path = Path(__file__).resolve().parents[2] / "data" / "API_keys" / "Klaviyo_private-api-key.json"
        with open(key_path) as f:
            api_key = json.load(f)["API_key"]
        return cls(api_key=api_key)

    def _qs(self, **params) -> str:
        return urlencode(
            {k: v for k, v in params.items() if v is not None},
            quote_via=quote,
            safe="[],'()$",
        )

    def _request(self, method: str, url: str) -> dict:
        max_retries = 8
        last_exc = None
        for attempt in range(max_retries):
            try:
                resp = self._session.request(method, url, timeout=30)
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", "2"))
                    sleep_time  = retry_after + random.uniform(0.5, 1.5) * (2 ** attempt)
                    print(f"[Klaviyo] rate limited (attempt {attempt+1}/{max_retries}), sleeping {sleep_time:.1f}s")
                    time.sleep(sleep_time)
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_exc = exc
                sleep_time = random.uniform(1, 2) * (2 ** attempt)
                print(f"[Klaviyo] error (attempt {attempt+1}/{max_retries}): {exc}, sleeping {sleep_time:.1f}s")
                time.sleep(sleep_time)
        raise Exception(f"Klaviyo request failed after {max_retries} attempts: {last_exc}")

    def _get_metric_ids(self) -> dict[str, str]:
        """Return {metric_name: metric_id} for TARGET_METRICS."""
        url   = f"{self.BASE_URL}/metrics"
        found: dict[str, str] = {}
        while url:
            data = self._request("GET", url)
            for metric in data.get("data", []):
                name = metric["attributes"].get("name")
                if name in self.TARGET_METRICS:
                    found[name] = metric["id"]
            url = data.get("links", {}).get("next")
            time.sleep(self.INTER_PAGE_DELAY)
        return found

    def _get_events(self, metric_id: str, metric_name: str, since_date: str) -> list[dict]:
        """Fetch all events for one metric, sideloading profile emails."""
        _since = since_date.replace("+00:00", "Z") if "T" in since_date else f"{since_date}T00:00:00Z"
        filter_str = (
            f"and(equals(metric_id,'{metric_id}'),"
            f"greater-than(datetime,{_since}))"
        )
        qs = self._qs(**{
            'filter':           filter_str,
            'include':          'profile',
            'fields[event]':    'datetime,event_properties',
            'fields[profile]':  'email',
            'page[size]':       100,
            'sort':             '-datetime',
        })
        url = f"{self.BASE_URL}/events?{qs}"

        events: list[dict] = []
        page = 0
        while url:
            data = self._request("GET", url)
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
                    "email"            : profile_email.get(profile_id),
                    "campaign_send_id" : props.get("$message"),
                    "campaign_name"    : props.get("Campaign Name"),
                    "metric"           : metric_name,
                    "timestamp"        : attrs.get("datetime"),
                })
            url  = data.get("links", {}).get("next")
            page += 1
            if page % 20 == 0:
                print(f"  [Klaviyo/{metric_name}] page {page} — {len(events)} events so far")
            time.sleep(self.INTER_PAGE_DELAY)

        return events

    def fetch_email_engagement(self, since_date: str = "2022-01-01") -> pd.DataFrame:
        """
        Fetch all email engagement events from Klaviyo and return a per-email
        aggregated DataFrame with columns:
          email, total_opens, total_clicks, total_bounces,
          total_unsubscribes, total_spam_complaints,
          click_to_open_rate, days_since_last_open, campaign_count.

        Returns an empty DataFrame (not None) if no metrics or events are found.
        """
        print("[Klaviyo] Fetching metric IDs...")
        metric_ids = self._get_metric_ids()
        print(f"[Klaviyo] Found metrics: {list(metric_ids.keys())}")

        if not metric_ids:
            return pd.DataFrame(columns=[
                "email", "total_opens", "total_clicks", "total_bounces",
                "total_unsubscribes", "total_spam_complaints",
                "click_to_open_rate", "days_since_last_open", "campaign_count",
            ])

        all_events: list[dict] = []
        for metric_name, metric_id in metric_ids.items():
            print(f"[Klaviyo] Fetching {metric_name}...")
            evts = self._get_events(metric_id, metric_name, since_date)
            print(f"  -> {len(evts)} events")
            all_events.extend(evts)

        if not all_events:
            return pd.DataFrame(columns=[
                "email", "total_opens", "total_clicks", "total_bounces",
                "total_unsubscribes", "total_spam_complaints",
                "click_to_open_rate", "days_since_last_open", "campaign_count",
            ])

        df = pd.DataFrame(all_events)
        df = df.dropna(subset=["email"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

        # Pivot metric counts per email
        counts = (
            df.groupby(["email", "metric"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        counts.columns.name = None
        rename = {
            "Opened Email"        : "total_opens",
            "Clicked Email"       : "total_clicks",
            "Bounced Email"       : "total_bounces",
            "Unsubscribed"        : "total_unsubscribes",
            "Marked Email as Spam": "total_spam_complaints",
        }
        counts = counts.rename(columns=rename)
        for col in rename.values():
            if col not in counts.columns:
                counts[col] = 0

        # click_to_open_rate — NaN when no opens
        counts["click_to_open_rate"] = (
            counts["total_clicks"] / counts["total_opens"].replace(0, float("nan"))
        )

        # days_since_last_open — NaN for customers with no opens
        last_open = (
            df[df["metric"] == "Opened Email"]
            .groupby("email")["timestamp"]
            .max()
            .reset_index()
            .rename(columns={"timestamp": "last_open_at"})
        )
        counts = counts.merge(last_open, on="email", how="left")
        now = pd.Timestamp.now(tz="UTC")
        counts["days_since_last_open"] = (now - counts["last_open_at"]).dt.days
        counts = counts.drop(columns=["last_open_at"])

        # campaign_count — distinct campaigns received (any metric)
        campaign_count = (
            df.dropna(subset=["campaign_send_id"])
            .groupby("email")["campaign_send_id"]
            .nunique()
            .reset_index()
            .rename(columns={"campaign_send_id": "campaign_count"})
        )
        counts = counts.merge(campaign_count, on="email", how="left")
        counts["campaign_count"] = counts["campaign_count"].fillna(0).astype(int)

        print(f"[Klaviyo] Done — {len(counts):,} unique emails with engagement data")
        return counts
