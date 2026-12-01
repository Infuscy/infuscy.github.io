#!/usr/bin/env python3
"""Render the social-preview image of The Spellbook of Azeroth:
img/social-card-azeroth.png.

A 1200x630 card in the cover's style (a dark guild binding with two tooled gilt rules,
the wheel of forces with its six gems lit, the title in the book's own font), written as
a self-contained HTML file (fonts inlined), screenshotted by headless Chrome and saved as
a palette PNG. The title and the subtitle (the first sentence of the book's opening
paragraph) come from the Markdown, so re-run this after changing them; the book's pages
point og:image/twitter:image here.

Usage:
    py scripts/make_azeroth_card.py [--chrome PATH]

Needs Chrome (or Edge) and Pillow (pip install pillow).
"""
import argparse
import base64
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True  # importing the build script must not leave __pycache__
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_azeroth as book  # noqa: E402

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.stderr.write("ERROR: Pillow is required (pip install pillow)\n")
    sys.exit(1)

OUT = os.path.join(book.SITE_ROOT, "img", "social-card-azeroth.png")
WIDTH, HEIGHT = 1200, 630
# the gems (as in the page below), the gilt and the parchment star: kept exact in the palette
WHEEL_COLOURS = ["#e38ed6", "#a6d867", "#f0d071", "#bba2f0", "#74d1a0", "#92c3ee", "#dcbd74", "#f1e8d3"]
CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><style>
@font-face {{ font-family: "Old East Text"; src: url(data:font/woff;base64,{regular}) format("woff"); font-weight: 400; font-style: normal; }}
@font-face {{ font-family: "Old East Text"; src: url(data:font/woff;base64,{italic}) format("woff"); font-weight: 400; font-style: italic; }}
* {{ box-sizing: border-box; margin: 0; }}
html, body {{ width: {w}px; height: {h}px; overflow: hidden; }}
body {{
  position: relative;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  padding: 0 120px 10px;
  background-color: #131420;
  background-image:
    radial-gradient(ellipse 48% 50% at 50% 30%, rgba(187,162,240,.16), transparent 70%),
    linear-gradient(180deg, #1c1d2c 0%, #131420 60%, #0a0a11 100%);
  color: #f1e8d3; text-align: center;
  font-family: "Old East Text", Cambria, serif;
}}
body::before, body::after {{ content: ""; position: absolute; border: 1.5px solid rgba(220,189,116,.38); border-radius: 10px; }}
body::before {{ inset: 22px; }}
body::after {{ inset: 32px; border-color: rgba(220,189,116,.17); }}
.cover-wheel {{ width: 190px; height: auto; margin-bottom: 16px; overflow: visible; }}
.wh-halo {{ fill: none; stroke: #dcbd74; stroke-width: .6; opacity: .4; }}
.wh-ring {{ fill: none; stroke: #dcbd74; stroke-width: 1.4; }}
.wh-axis {{ fill: none; stroke: #dcbd74; stroke-width: .9; stroke-dasharray: 2 3; opacity: .55; }}
.wh-core {{ fill: #131420; stroke: #dcbd74; stroke-width: 1.4; }}
.wh-star {{ fill: #f1e8d3; }}
.wh-gem {{ stroke: #131420; stroke-width: 1.4; stroke-linejoin: round; }}
.wh-arcane {{ fill: #e38ed6; }} .wh-fel {{ fill: #a6d867; }} .wh-light {{ fill: #f0d071; }}
.wh-void {{ fill: #bba2f0; }} .wh-life {{ fill: #74d1a0; }} .wh-death {{ fill: #92c3ee; }}
h1 {{ position: relative; font-size: 84px; font-weight: 400; line-height: 1.04; letter-spacing: .005em;
      text-wrap: balance; text-shadow: 0 3px 18px rgba(0,0,0,.4); }}
.sub {{ position: relative; max-width: 900px; margin-top: 20px; font-size: 29px; font-style: italic; line-height: 1.38;
        color: #c9c4d6; text-wrap: balance; }}
.by {{ position: relative; margin-top: 22px; font-size: 23px; font-variant-caps: all-small-caps; letter-spacing: .2em;
       color: #dcbd74; }}
</style></head><body>
{emblem}
<h1>{title}</h1>
<p class="sub">{subtitle}</p>
<p class="by">{author} · unofficial fan work · free to read online</p>
</body></html>
"""


def b64(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=next((p for p in CHROME_PATHS if os.path.isfile(p)), None))
    ap.add_argument("--raw", help="also keep Chrome's full-colour screenshot here (to compare palettes)")
    args = ap.parse_args()
    if not args.chrome or not os.path.isfile(args.chrome):
        sys.stderr.write("ERROR: Chrome/Edge not found; pass --chrome PATH\n")
        return 1
    with open(book.DEFAULT_SRC, encoding="utf-8") as fh:
        title, _date, intro, _sections = book.parse_book(fh.read())
    # the card's subtitle is the opening paragraph's first sentence, as on the cover
    subtitle = book.md_inline(" ".join(intro)).partition(". ")[0] + "."

    html = PAGE.format(
        w=WIDTH, h=HEIGHT,
        regular=b64(os.path.join(book.FONT_DIR, "old-east-text-regular.woff")),
        italic=b64(os.path.join(book.FONT_DIR, "old-east-text-italic.woff")),
        emblem=book.wheel("cover-wheel", variant="cover"),
        title=book.attr(title), subtitle=subtitle, author=book.AUTHOR)

    with tempfile.TemporaryDirectory() as tmp:
        page = os.path.join(tmp, "card.html")
        shot = os.path.join(tmp, "card.png")
        with open(page, "w", encoding="utf-8") as fh:
            fh.write(html)
        subprocess.run([args.chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=1", f"--window-size={WIDTH},{HEIGHT}",
                        "--virtual-time-budget=4000", f"--user-data-dir={os.path.join(tmp, 'profile')}",
                        "--blink-settings=preferredColorScheme=1",
                        f"--screenshot={shot}", "file:///" + page.replace("\\", "/")],
                       check=True, capture_output=True, timeout=120)
        img = Image.open(shot).convert("RGB")
        if args.raw:
            img.save(args.raw)
        if img.size != (WIDTH, HEIGHT):
            raise SystemExit(f"ERROR: screenshot is {img.size}, expected {(WIDTH, HEIGHT)}")
        # 256 colours with dithering, as for the other books' cards: the glow stays smooth.
        # Median cut alone spends its colours on the dark gradient and greys out the small
        # gems, so the palette is its 248 colours plus the eight colours of the wheel.
        # Only link previews fetch this image, never a reader loading the page.
        base = img.quantize(256 - len(WHEEL_COLOURS), method=Image.Quantize.MEDIANCUT)
        palette = base.getpalette()[:3 * (256 - len(WHEEL_COLOURS))]
        for hexc in WHEEL_COLOURS:
            palette += [int(hexc[i:i + 2], 16) for i in (1, 3, 5)]
        pal_img = Image.new("P", (1, 1))
        pal_img.putpalette(palette)
        img.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG).save(OUT, optimize=True)
    print(f"wrote {os.path.relpath(OUT, book.SITE_ROOT)} ({os.path.getsize(OUT) / 1024:.1f} KB, {WIDTH}x{HEIGHT})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
