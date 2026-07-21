"""colab_dashboard.py — render the channel dashboard from BigQuery dash_* tables.

Reads `moodies-475114.Moodies.dash_channel_segment_monthly` (and related dash_* tables
written by `dashboard.build_all` / `dashboard.bq_writer.write_all`). Draws, per channel:
  * the number of customers per segment,
  * 5 segment lines: 3 months factual history (solid) + 3 months forecast (dashed)
    with a shaded uncertainty band — the forecast-chart style.

Designed to paste into a Google Colab notebook. In Colab, authenticate with:

    from google.colab import auth
    auth.authenticate_user()
    PROJECT = "moodies-475114"

Then call:  show_channel("Google Ads")   /   list_channels()

Locally it falls back to the service-account key under data/API_keys/.
"""
from __future__ import annotations

from shared.paths import BQ_LOCATION, GCP_PROJECT, bq_table

PROJECT = GCP_PROJECT
TABLE = bq_table("dash_channel_segment_monthly")
LOCATION = BQ_LOCATION

SEGMENT_DESCRIPTIONS = {
    "VIP-klanten": "Hoogste totale waarde — kopen het vaakst en/of het meest.",
    "Hoogwaardig": "Bovengemiddelde besteding — loyale kopers met grote/meerdere orders.",
    "Gemiddeld": "Doorsnee klant — gemiddelde besteding en aankoopfrequentie.",
    "Instappers": "Recent/laagdrempelig ingestapt — beperkte besteding, groeipotentieel.",
    "Eenmalig / laag": "Eén aankoop of lage waarde — grootste groep, laagste individuele CLV.",
}


def _client():
    """BigQuery client: Colab ADC if available, else local service-account key."""
    from google.cloud import bigquery

    try:  # Colab / ADC
        return bigquery.Client(project=PROJECT, location=LOCATION)
    except Exception:
        from pathlib import Path

        from google.oauth2 import service_account

        cred = (
            Path(__file__).resolve().parents[2]
            / "data" / "API_keys" / "moodies-475114-b7890036b01f.json"
        )
        creds = service_account.Credentials.from_service_account_file(
            str(cred),
            scopes=["https://www.googleapis.com/auth/bigquery",
                    "https://www.googleapis.com/auth/cloud-platform"],
        )
        return bigquery.Client(project=PROJECT, credentials=creds, location=LOCATION)


def load() -> "pd.DataFrame":  # noqa: F821
    import pandas as pd  # noqa: F401

    return _client().query(f"SELECT * FROM `{TABLE}`").to_dataframe()


def list_channels(df=None):
    df = load() if df is None else df
    return (
        df.groupby("channel")
        .agg(customers=("channel_customer_count", "first"),
             total_clv=("channel_total_clv", "first"))
        .sort_values("total_clv", ascending=False)
    )


def show_channel(channel: str, df=None) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    df = load() if df is None else df
    d = df[df["channel"] == channel].copy()
    if d.empty:
        print(f"No data for channel '{channel}'. Options: {sorted(df['channel'].unique())}")
        return
    d["month_date"] = pd.to_datetime(d["month_date"])

    total_clv = float(d["channel_total_clv"].iloc[0])
    n_cust = int(d["channel_customer_count"].iloc[0])
    seg_counts = (
        d.drop_duplicates("segment").set_index("segment")["segment_customer_count"]
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.get_cmap("tab10")
    for i, (segment, g) in enumerate(d.groupby("segment")):
        g = g.sort_values(["month_date", "is_forecast"])
        color = cmap(i % 10)
        hist = g[~g["is_forecast"]]
        fc = g[g["is_forecast"]]
        ax.plot(hist["month_date"], hist["avg_clv_actual"], "-", color=color, lw=2.2,
                label=f"{segment} (n={int(seg_counts.get(segment, 0))})")
        ax.plot(fc["month_date"], fc["avg_clv_forecast"], "--", color=color, lw=1.8)
        ax.fill_between(fc["month_date"], fc["avg_clv_low"], fc["avg_clv_high"],
                        color=color, alpha=0.15)

    # forecast boundary marker (current month = last history point)
    boundary = d[~d["is_forecast"]]["month_date"].max()
    ax.axvline(boundary, color="grey", ls=":", lw=1)
    ax.text(boundary, ax.get_ylim()[1], "  prognose →", va="top", color="grey", fontsize=9)

    ax.set_title(
        f"{channel}  —  Totale CLV €{total_clv:,.2f}  |  {n_cust} huidige klanten\n"
        f"Besteding per actieve klant per maand (3 mnd feitelijk + 3 mnd prognose)",
        fontsize=12,
    )
    ax.set_xlabel("Maand")
    ax.set_ylabel("Besteding per actieve klant (€)")
    ax.legend(title="Segment (vast=feitelijk, stippel=prognose)", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    plt.show()

    # Contribution bar chart: total CLV per segment (what makes up the channel CLV)
    if "segment_total_clv" in d.columns:
        seg_tot = (
            d.drop_duplicates("segment").set_index("segment")["segment_total_clv"]
            .sort_values(ascending=True)
        )
        fig2, ax2 = plt.subplots(figsize=(11, 3.6))
        seg_list = list(seg_tot.index)
        colors2 = [cmap(sorted(d["segment"].unique()).index(s) % 10) for s in seg_list]
        bars = ax2.barh(seg_list, seg_tot.values, color=colors2)
        grand = float(seg_tot.sum()) or 1.0
        for b, v in zip(bars, seg_tot.values):
            ax2.text(b.get_width(), b.get_y() + b.get_height() / 2,
                     f"  €{v:,.2f} ({v / grand * 100:.0f}%)", va="center", fontsize=9)
        ax2.set_title(f"{channel} — waar komt de kanaal-CLV vandaan? (totaal per segment)",
                      fontsize=12)
        ax2.set_xlabel("Totale CLV (€) — som = kanaaltotaal")
        ax2.grid(True, axis="x", alpha=0.25)
        fig2.tight_layout()
        plt.show()

    print(f"\n{channel}: €{total_clv:,.2f} totale CLV over {n_cust} huidige klanten")
    print("Klanten per segment:")
    for seg, n in seg_counts.items():
        print(f"  {seg}: {int(n)}")

    print("\nUitleg van de segmenten (waarde & loyaliteit, niet recentheid):")
    for seg in seg_counts.index:
        print(f"  • {seg}: {SEGMENT_DESCRIPTIONS.get(seg, 'Segment op basis van klantwaarde.')}")


if __name__ == "__main__":
    import sys

    data = load()
    print(list_channels(data).to_string())
    sel = sys.argv[1] if len(sys.argv) > 1 else list_channels(data).index[0]
    print(f"\nRendering channel: {sel}")
    show_channel(sel, data)
