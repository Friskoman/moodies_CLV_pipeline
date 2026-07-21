"""Derive v1/v2 mock evolution images from real dashboard screenshots.

Input (must exist):
  screenshots/dashboard_evolution/03_overzicht_boven.png
  screenshots/dashboard_evolution/03_overzicht_onder.png

Output:
  01_vroege_prototype.png
  02_eerste_streamlit.png
  03_huidige_versie.png  (stitched real captures)
  00_timeline_collage.png
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

DIR = Path(__file__).resolve().parents[2] / "screenshots" / "dashboard_evolution"
PURPLE = (91, 45, 126)
PINK = (232, 102, 154)
GREY_BG = (250, 250, 250)
ERROR_BG = (253, 237, 236)
ERROR_RED = (192, 57, 43)
WARN_BG = (255, 244, 229)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "arial.ttf",
    ]
    if bold:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ] + candidates
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _paste_rect(draw: ImageDraw.ImageDraw, xy, fill, outline=None):
    draw.rectangle(xy, fill=fill, outline=outline)


def _stitch_current(top: Image.Image, bottom: Image.Image) -> Image.Image:
    w = max(top.width, bottom.width)
    h = top.height + bottom.height
    out = Image.new("RGB", (w, h), (245, 242, 248))
    out.paste(top.convert("RGB"), (0, 0))
    out.paste(bottom.convert("RGB"), (0, top.height))
    return out


def _make_v1(top: Image.Image, bottom: Image.Image) -> Image.Image:
    """Early prototype: same layout skeleton, broken data, grey header, chart error."""
    w, h = top.width, top.height
    img = top.convert("RGB")
    img = ImageEnhance.Color(img).enhance(0.35)
    img = ImageEnhance.Brightness(img).enhance(1.05)
    draw = ImageDraw.Draw(img)

    # Flatten purple hero → grey block
    _paste_rect(draw, (int(w * 0.19), int(h * 0.10), w - 8, int(h * 0.27)), (232, 232, 232), "#CCC")
    draw.text((int(w * 0.21), int(h * 0.12)), "Overzicht — April 2026", fill="#333", font=_font(22, True))
    draw.text((int(w * 0.21), int(h * 0.19)), "Alle acquisitiekanalen · data uit parquet-cache", fill="#666", font=_font(11))

    # Hide green refresh toast
    _paste_rect(draw, (8, int(h * 0.08), int(w * 0.18), int(h * 0.22)), GREY_BG, "#DDD")

    # Broken KPIs
    kpi_y1, kpi_y2 = int(h * 0.30), int(h * 0.46)
    labels_vals = [
        ("Kanalen", "3"),
        ("Actieve klanten", "—"),
        ("Gemiddelde CLV", "N/B"),
        ("Omzet deze maand", "€0"),
    ]
    for i, (lbl, val) in enumerate(labels_vals):
        x1 = int(w * 0.20 + i * 0.195)
        x2 = x1 + int(w * 0.18)
        _paste_rect(draw, (x1, kpi_y1, x2, kpi_y2), "#FFF", "#CCC")
        draw.text((x1 + 8, kpi_y1 + 6), lbl, fill="#666", font=_font(10))
        draw.text((x1 + 8, kpi_y1 + 28), val, fill="#111", font=_font(18, True))

    # Warning line
    _paste_rect(draw, (int(w * 0.20), int(h * 0.47), w - 8, int(h * 0.52)), WARN_BG, "#E0C080")
    draw.text((int(w * 0.21), int(h * 0.485)), "⚠ Order-kanaaldata ontbreekt — draai build_all", fill="#856404", font=_font(10))

    # Mask tracking captions + yellow TW bar
    _paste_rect(draw, (int(w * 0.20), int(h * 0.52), w - 8, int(h * 0.64)), GREY_BG)
    draw.text((int(w * 0.21), int(h * 0.545)), "Kanalen deze maand", fill="#333", font=_font(14, True))

    # Break channel metrics (keep names visible, hide values)
    for row, y_frac in enumerate([0.62, 0.74, 0.86]):
        y1, y2 = int(h * y_frac), int(h * (y_frac + 0.10))
        _paste_rect(draw, (int(w * 0.58), y1, int(w * 0.78), y2), "#FFF", "#DDD")
        draw.text((int(w * 0.59), y1 + 8), "Groei: —", fill="#666", font=_font(10))
        _paste_rect(draw, (int(w * 0.40), y1, int(w * 0.57), y2), "#FFF", "#DDD")
        draw.text((int(w * 0.41), y1 + 8), "Gem. CLV: —", fill="#666", font=_font(10))

    # Bottom: chart error + empty prognose
    bot = bottom.convert("RGB")
    bot = ImageEnhance.Color(bot).enhance(0.35)
    bdraw = ImageDraw.Draw(bot)
    bw, bh = bot.size
    _paste_rect(bdraw, (0, 0, bw, int(bh * 0.55)), ERROR_BG, "#E6B0AA")
    bdraw.text((int(bw * 0.25), int(bh * 0.12)), "Gemiddelde CLV per kanaal — deze maand", fill="#666", font=_font(13, True))
    bdraw.text((int(bw * 0.18), int(bh * 0.22)), "Plotly chart error: geen geldige spend_per_customer", fill=ERROR_RED, font=_font(12))
    bdraw.text((int(bw * 0.32), int(bh * 0.30)), "[ st.dataframe fallback ]", fill="#999", font=_font(11))
    _paste_rect(bdraw, (int(bw * 0.19), int(bh * 0.58), bw - 8, bh - 8), GREY_BG)
    bdraw.text((int(bw * 0.21), int(bh * 0.62)), "CLV-prognose (BG/NBD model)", fill="#888", font=_font(13, True))
    bdraw.text((int(bw * 0.21), int(bh * 0.68)), "clv_scores.parquet niet gevonden", fill=ERROR_RED, font=_font(11))
    for i in range(4):
        x1 = int(bw * 0.20 + i * 0.195)
        _paste_rect(bdraw, (x1, int(bh * 0.76), x1 + int(bw * 0.17), int(bh * 0.90)), "#FFF", "#DDD")
        bdraw.text((x1 + 10, int(bh * 0.82)), "—", fill="#999", font=_font(16))

    out = Image.new("RGB", (w, h + bot.height), GREY_BG)
    out.paste(img, (0, 0))
    out.paste(bot, (0, h))
    return out


def _make_v2(top: Image.Image, bottom: Image.Image) -> Image.Image:
    """First Streamlit: real layout, GA4-era labels, no order-tracking / prognose."""
    w, h = top.width, top.height
    img = top.convert("RGB")
    draw = ImageDraw.Draw(img)

    # Subtitle → GA4 cohort era
    _paste_rect(draw, (int(w * 0.19), int(h * 0.20), w - 8, int(h * 0.27)), PURPLE)
    draw.text(
        (int(w * 0.21), int(h * 0.205)),
        "Alle acquisitiekanalen · huidige klanten (GA4)",
        fill="#FFFFFFDD",
        font=_font(11),
    )

    # KPI row: rename + replace 4th metric
    _paste_rect(draw, (int(w * 0.51), int(h * 0.305), int(w * 0.70), int(h * 0.325)), "#FFF", "#DDD")
    draw.text((int(w * 0.52), int(h * 0.307)), "Gem. besteding/klant", fill="#666", font=_font(9))

    _paste_rect(draw, (int(w * 0.74), int(h * 0.30), w - 8, int(h * 0.46)), "#FFF", "#C9BFD6")
    draw.text((int(w * 0.75), int(h * 0.305)), "GA4-dekking vs TW", fill="#666", font=_font(9))
    draw.text((int(w * 0.75), int(h * 0.335)), "18%", fill=ERROR_RED, font=_font(20, True))

    # Remove Shopify tracking lines + TW warning (not in v2 era)
    _paste_rect(draw, (int(w * 0.19), int(h * 0.47), w - 8, int(h * 0.64)), (245, 242, 248))

    # Change Groei → Vs vorige maand % only on first two rows
    for y_frac in [0.62, 0.74]:
        y1 = int(h * y_frac)
        _paste_rect(draw, (int(w * 0.62), y1, int(w * 0.78), y1 + int(h * 0.10)), "#FFF", "#DDD")
        draw.text((int(w * 0.63), y1 + 10), "Vs v.m.", fill="#666", font=_font(9))
        draw.text((int(w * 0.63), y1 + 26), "-4.2%", fill=ERROR_RED, font=_font(11, True))

    # Bottom: keep bar chart, hide CLV prognose block
    bot = bottom.convert("RGB")
    bdraw = ImageDraw.Draw(bot)
    bw, bh = bot.size
    _paste_rect(bdraw, (int(bw * 0.19), int(bh * 0.52), bw - 8, bh - 5), (245, 242, 248))
    bdraw.text((int(bw * 0.21), int(bh * 0.56)), "CLV-prognose (BG/NBD): laden…", fill="#888", font=_font(12))
    # Retitle chart
    _paste_rect(bdraw, (int(bw * 0.19), int(bh * 0.02), int(bw * 0.75), int(bh * 0.08)), (245, 242, 248))
    bdraw.text(
        (int(bw * 0.21), int(bh * 0.03)),
        "Besteding per klant — GA4 cohort (n=1.612)",
        fill="#666",
        font=_font(12, True),
    )

    out = Image.new("RGB", (w, h + bot.height), (245, 242, 248))
    out.paste(img, (0, 0))
    out.paste(bot, (0, h))
    return out


def _collage(paths: list[Path], labels: list[str], captions: list[str], out: Path) -> None:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    target_h = 520
    scaled = []
    for im in imgs:
        ratio = target_h / im.height
        scaled.append(im.resize((int(im.width * ratio), target_h), Image.Resampling.LANCZOS))

    gap = 16
    total_w = sum(im.width for im in scaled) + gap * (len(scaled) - 1)
    canvas = Image.new("RGB", (total_w + 40, target_h + 90), (238, 238, 238))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 8), "Moodies CLV Dashboard — iteratie-overzicht", fill="#111", font=_font(18, True))

    x = 20
    for im, lbl, cap in zip(scaled, labels, captions):
        canvas.paste(im, (x, 40))
        draw.text((x, target_h + 48), lbl, fill="#111", font=_font(12, True))
        draw.text((x, target_h + 68), cap, fill="#555", font=_font(10))
        x += im.width + gap

    canvas.save(out, dpi=(120, 120))


def main() -> None:
    top_path = DIR / "03_overzicht_boven.png"
    bot_path = DIR / "03_overzicht_onder.png"
    if not top_path.exists() or not bot_path.exists():
        raise SystemExit(f"Missing screenshots in {DIR}")

    top = Image.open(top_path)
    bottom = Image.open(bot_path)

    current = _stitch_current(top, bottom)
    current.save(DIR / "03_huidige_versie.png")

    v1 = _make_v1(top, bottom)
    v1.save(DIR / "01_vroege_prototype.png")

    v2 = _make_v2(top, bottom)
    v2.save(DIR / "02_eerste_streamlit.png")

    # Thumbnails for collage (top portion only for readability)
    v1_thumb = v1.resize((int(v1.width * 520 / v1.height), 520), Image.Resampling.LANCZOS)
    v2_thumb = v2.resize((int(v2.width * 520 / v2.height), 520), Image.Resampling.LANCZOS)
    cur_thumb = current.resize((int(current.width * 520 / current.height), 520), Image.Resampling.LANCZOS)
    v1_thumb.save(DIR / "_tmp_v1.png")
    v2_thumb.save(DIR / "_tmp_v2.png")
    cur_thumb.save(DIR / "_tmp_v3.png")

    _collage(
        [DIR / "_tmp_v1.png", DIR / "_tmp_v2.png", DIR / "_tmp_v3.png"],
        ["Vroege prototype", "Eerste Streamlit", "Huidige versie"],
        [
            "Zelfde UI · kapotte data · geen prognose",
            "GA4-cohort · Moodies-branding · beperkte dekking",
            "Echte screenshots · volledige pipeline",
        ],
        DIR / "00_timeline_collage.png",
    )
    for p in ["_tmp_v1.png", "_tmp_v2.png", "_tmp_v3.png"]:
        (DIR / p).unlink(missing_ok=True)

    print("Geschreven naar", DIR)
    for name in ["01_vroege_prototype.png", "02_eerste_streamlit.png", "03_huidige_versie.png", "00_timeline_collage.png"]:
        print(" ", DIR / name)


if __name__ == "__main__":
    main()
