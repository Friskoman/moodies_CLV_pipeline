"""Plotly charts for the CLV dashboard."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from dashboard.aggregations import segment_value
from dashboard.ui_theme import (
    PINK,
    PURPLE,
    is_dark_theme,
    ordered_segments,
    plotly_colors,
    seg_color,
)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _chart_colors() -> dict[str, str]:
    """High-contrast palette for embedded Streamlit charts."""
    if is_dark_theme():
        return plotly_colors()
    # Light Streamlit embed: force dark ink on white (template defaults are too faint)
    return {
        "paper": "#FFFFFF",
        "plot": "#FFFFFF",
        "grid": "#B8AEC9",
        "text": "#1A1A2E",
        "muted": "#3D3D5C",
        "vline": "#5B2D7E",
    }


def _base_layout(**extra) -> dict:
    c = _chart_colors()
    title_font = dict(color=c["text"], size=13, family="Arial, sans-serif")
    return dict(
        paper_bgcolor=c["paper"],
        plot_bgcolor=c["plot"],
        font=dict(color=c["text"], size=12, family="Arial, sans-serif"),
        title_font=title_font,
        **extra,
    )


def _style_axes(fig: go.Figure) -> go.Figure:
    c = _chart_colors()
    axis_title = dict(color=c["text"], size=13, family="Arial, sans-serif")
    tick = dict(color=c["text"], size=12, family="Arial, sans-serif")
    fig.update_xaxes(
        title_font=axis_title,
        tickfont=tick,
        gridcolor=c["grid"],
        linecolor=c["grid"],
        zerolinecolor=c["grid"],
    )
    fig.update_yaxes(
        title_font=axis_title,
        tickfont=tick,
        gridcolor=c["grid"],
        linecolor=c["grid"],
        zerolinecolor=c["grid"],
    )
    return fig


def _style_legend(fig: go.Figure, **legend_kw) -> go.Figure:
    c = _chart_colors()
    base = dict(
        font=dict(color=c["text"], size=11, family="Arial, sans-serif"),
        title_font=dict(color=c["text"], size=12, family="Arial, sans-serif"),
        bgcolor=c["paper"],
        bordercolor=c["grid"],
        borderwidth=1,
    )
    base.update(legend_kw)
    fig.update_layout(legend=base)
    return fig


def forecast_chart(
    df: pd.DataFrame,
    channel: str,
    *,
    trends: pd.DataFrame | None = None,
    focus_segment: str | None = None,
) -> go.Figure:
    """Monthly spend per active customer — history + forecast.

    ``focus_segment=None``: all segments, lines only (no min–max band).
    ``focus_segment`` set: that segment only, with min–max band.
    """
    d = trends.copy() if trends is not None else df[df["channel"] == channel].copy()
    segments = ordered_segments(d["segment"].unique().tolist())
    if focus_segment is not None and focus_segment not in segments:
        focus_segment = None
    colors = _chart_colors()
    fig = go.Figure()
    hist_end = d[~d["is_forecast"]]["month_date"].max()

    for idx, seg in enumerate(segments):
        if focus_segment is not None and seg != focus_segment:
            continue
        g = d[d["segment"] == seg].sort_values(["month_date", "is_forecast"])
        color = seg_color(seg, idx)
        marker_style = dict(size=7, color=color, line=dict(width=1, color=color))
        marker_fc = dict(size=5, color=color, line=dict(width=1, color=color))
        hist = g[~g["is_forecast"]]
        fc = g[g["is_forecast"] & g["avg_clv_forecast"].notna()].sort_values("month_date")

        if not hist.empty:
            fig.add_trace(go.Scatter(
                x=hist["month_date"], y=hist["avg_clv_actual"],
                mode="lines+markers", name=seg,
                line=dict(color=color, width=2.5), marker=marker_style,
                showlegend=False,
                customdata=hist[["n_month"]].to_numpy(),
                hovertemplate="€%{y:,.2f} · %{customdata[0]} actieve klanten (feitelijk)<extra>"
                              f"{seg}</extra>",
            ))

        if not hist.empty and not fc.empty:
            last = hist.iloc[-1]
            x_fc = pd.concat([
                pd.Series([last["month_date"]]),
                fc["month_date"],
            ], ignore_index=True)
            y_fc = pd.concat([
                pd.Series([last["avg_clv_actual"]]),
                fc["avg_clv_forecast"],
            ], ignore_index=True)
            n_fc = pd.concat([
                pd.Series([last["n_month"]]),
                fc["n_month"],
            ], ignore_index=True)
            fig.add_trace(go.Scatter(
                x=x_fc, y=y_fc,
                mode="lines+markers", name=f"{seg} — prognose",
                line=dict(color=color, width=2, dash="dash"), marker=marker_fc,
                showlegend=False,
                customdata=n_fc.to_numpy().reshape(-1, 1),
                hovertemplate="€%{y:,.2f} · ~%{customdata[0]} actieve klanten (verwacht)"
                              f"<extra>{seg}</extra>",
            ))
        elif not fc.empty:
            fig.add_trace(go.Scatter(
                x=fc["month_date"], y=fc["avg_clv_forecast"],
                mode="lines+markers", name=f"{seg} — prognose",
                line=dict(color=color, width=2, dash="dash"), marker=marker_fc,
                showlegend=False,
                customdata=fc[["n_month"]].to_numpy(),
                hovertemplate="€%{y:,.2f} · ~%{customdata[0]} actieve klanten (verwacht)"
                              f"<extra>{seg}</extra>",
            ))

        if (
            focus_segment is not None
            and focus_segment == seg
            and not fc.empty
            and fc["avg_clv_low"].notna().any()
        ):
            x_band = fc["month_date"]
            y_hi = fc["avg_clv_high"]
            y_lo = fc["avg_clv_low"]
            fig.add_trace(go.Scatter(
                x=pd.concat([x_band, x_band[::-1]], ignore_index=True),
                y=pd.concat([y_hi, y_lo[::-1]], ignore_index=True),
                mode="lines",
                fill="toself",
                fillcolor=_hex_to_rgba(color, 0.18),
                line=dict(width=0, color=color),
                marker=dict(size=0, color=color),
                name=f"{seg} — band",
                showlegend=False,
                hoverinfo="skip",
            ))

    if pd.notna(hist_end):
        fig.add_shape(
            type="line", x0=hist_end, x1=hist_end, y0=0, y1=1, yref="paper",
            line=dict(color=colors["vline"], dash="dot", width=1),
        )
        fig.add_annotation(
            x=hist_end, y=1, yref="paper", text="prognose →",
            showarrow=False, xanchor="left",
            font=dict(size=12, color=colors["text"], family="Arial, sans-serif"),
        )

    fig.update_layout(
        **_base_layout(
            xaxis_title="Maand",
            yaxis_title="Besteding per actieve klant (€)",
            height=460,
            margin=dict(b=60, l=60, r=20, t=30),
            hovermode="x unified",
            showlegend=False,
        )
    )
    _style_axes(fig)
    fig.update_yaxes(tickprefix="€", tickformat=",.2f", hoverformat=",.2f")
    fig.update_traces(
        hoverlabel=dict(
            bgcolor=_chart_colors()["paper"],
            font_color=_chart_colors()["text"],
            bordercolor=_chart_colors()["grid"],
        )
    )
    return fig


def contribution_chart(
    df: pd.DataFrame,
    channel: str,
    *,
    summary: pd.DataFrame | None = None,
    ch_total: float | None = None,
) -> go.Figure:
    if summary is not None and not summary.empty:
        sv = summary.set_index("segment")
        rev_col = "total_revenue"
        denom = ch_total if ch_total is not None else float(sv[rev_col].sum()) or 1.0
    else:
        sv = segment_value(df, channel)
        if "total_clv" not in sv.columns or sv.empty:
            return go.Figure()
        rev_col = "total_clv"
        denom = ch_total if ch_total is not None else float(
            df.loc[df["channel"] == channel, "channel_total_clv"].iloc[0]
        )
        if denom <= 0:
            denom = float(sv[rev_col].sum()) or 1.0
        sv = sv.set_index("segment")

    segments = ordered_segments(sv.index.tolist())
    sv = sv.reindex(segments).dropna(subset=[rev_col])
    c = _chart_colors()
    bar_colors = [seg_color(s, i) for i, s in enumerate(sv.index)]
    pct = (sv[rev_col] / denom * 100).round(1)

    fig = go.Figure(go.Bar(
        x=sv[rev_col], y=sv.index, orientation="h",
        marker=dict(color=bar_colors),
        text=[f"€{v:,.2f}  ({p:.1f}%)" for v, p in zip(sv[rev_col], pct)],
        textposition="outside",
        textfont=dict(color=c["text"], size=11),
        hovertemplate="%{y}<br>Behaalde omzet: €%{x:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(
            xaxis_title=f"Behaalde omzet (€) — kanaaltotaal €{denom:,.2f}",
            height=300,
            margin=dict(l=10, r=80, t=20, b=50),
            showlegend=False,
        )
    )
    _style_axes(fig)
    fig.update_xaxes(tickprefix="€", tickformat=",.2f")
    fig.update_yaxes(autorange="reversed")
    return fig


def overview_compare_chart(overview: pd.DataFrame) -> go.Figure:
    """Horizontal bar: avg CLV (monthly spend per active customer) per channel."""
    c = _chart_colors()
    d = overview.sort_values("spend_per_customer", ascending=True)
    bar_color = PINK if is_dark_theme() else PURPLE

    fig = go.Figure(go.Bar(
        x=d["spend_per_customer"],
        y=d["channel"],
        orientation="h",
        marker=dict(color=bar_color),
        text=[f"€{v:,.2f}" for v in d["spend_per_customer"]],
        textposition="outside",
        textfont=dict(color=c["text"], size=11),
        hovertemplate="%{y}<br>Gem. CLV: €%{x:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(
            title="Gemiddelde CLV per kanaal — deze maand",
            height=max(280, 40 * len(d)),
            margin=dict(l=10, r=80, t=50, b=40),
            showlegend=False,
        )
    )
    _style_axes(fig)
    fig.update_xaxes(title="Gemiddelde CLV (€)", tickprefix="€", tickformat=",.2f")
    return fig
