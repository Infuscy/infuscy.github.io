#!/usr/bin/env python3
"""Render the social-preview image of How DeepSeek Works:
img/social-card-deepseek.png.

A 1200x630 card in the cover's style: a dark blueprint sheet with its drawing grid, the
five-by-five grid of outlined cells and the one orange unit square ("one square = 890
bytes", Figure 1.1 of the book), the title in the book's Segoe UI cover face, the
subtitle in Georgia and the byline. The emblem is emblem() from scripts/build_deepseek.py;
the title, subtitle, author and date come from the same module, so re-run this when they
change. The book's pages point og:image/twitter:image here.

Usage:
    py scripts/make_deepseek_card.py [--chrome PATH] [--raw out.png]

Needs Chrome (or Edge) and Pillow (pip install pillow).
"""
import argparse
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True  # importing the build script must not leave __pycache__
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_deepseek as book  # noqa: E402

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.stderr.write("ERROR: Pillow is required (pip install pillow)\n")
    sys.exit(1)

OUT = os.path.join(book.SITE_ROOT, "img", "social-card-deepseek.png")
WIDTH, HEIGHT = 1200, 630
# the orange unit, sky, paper, mist and the binding colours: kept exact in the palette
CARD_COLOURS = ["#ff8a4c", "#8fc0f7", "#edf4fc", "#b9cfe6", "#102a44", "#0b2036", "#071728"]
CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; margin: 0; }}
html, body {{ width: {w}px; height: {h}px; overflow: hidden; }}
body {{
  position: relative;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  padding: 30px 80px 34px;
  background-color: #0b2036;
  background-image:
    linear-gradient(rgba(143,192,247,.085) 1px, transparent 1px),
    linear-gradient(90deg, rgba(143,192,247,.085) 1px, transparent 1px),
    radial-gradient(ellipse 52% 52% at 50% 36%, rgba(127,184,245,.2), transparent 72%),
    linear-gradient(180deg, #102a44 0%, #0b2036 58%, #071728 100%);
  background-size: 30px 30px, 30px 30px, auto, auto;
  color: #edf4fc; text-align: center;
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}}
body::before, body::after {{ content: ""; position: absolute; border-radius: 8px; pointer-events: none; }}
body::before {{ inset: 18px; border: 1.5px solid rgba(143,192,247,.36); }}
body::after {{ inset: 27px; border: 1px solid rgba(143,192,247,.15); }}
.eyebrow {{ position: relative; font-size: 17px; font-weight: 700; letter-spacing: .23em; color: #8fc0f7; }}
.emblem {{ position: relative; width: 144px; height: 144px; margin: 11px 0 1px; overflow: visible; color: #8fc0f7; }}
.emblem .ds-frame {{ fill: rgba(127,184,245,.045); stroke: #8fc0f7; stroke-width: 1.5; }}
.emblem .ds-grid {{ fill: none; stroke: #8fc0f7; stroke-width: .9; opacity: .42; }}
.emblem .ds-tick {{ fill: none; stroke: #8fc0f7; stroke-width: 1.3; opacity: .55; }}
.emblem .ds-unit {{ fill: #ff8a4c; filter: drop-shadow(0 0 9px rgba(255,138,76,.7)); }}
.caption {{ position: relative; margin-bottom: 9px; font-family: Consolas, "Cascadia Mono", monospace;
           font-size: 12.5px; letter-spacing: .17em; color: #b9cfe6; }}
h1 {{ position: relative; font-size: 86px; font-weight: 700; line-height: 1.02; letter-spacing: -.034em;
      color: #edf4fc; text-shadow: 0 3px 20px rgba(0,0,0,.42); }}
.sub {{ position: relative; margin-top: 11px; font-family: Georgia, "Times New Roman", serif;
        font-size: 31px; line-height: 1.3; color: #b9cfe6; }}
.by {{ position: relative; margin-top: 15px; font-size: 16.5px; font-weight: 600; letter-spacing: .19em;
       color: #8fc0f7; }}
.facts {{ position: relative; margin-top: 6px; font-size: 16px; letter-spacing: .02em; color: #b9cfe6; }}
</style></head><body>
<p class="eyebrow">A TECHNICAL BOOK · SECOND REVIEW</p>
{emblem}
<p class="caption">ONE SQUARE = 890 BYTES</p>
<h1>{title}</h1>
<p class="sub">{subtitle}</p>
<p class="by">{author} · {date}</p>
<p class="facts">31 chapters · 6 appendices · 93 original figures</p>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=next((p for p in CHROME_PATHS if os.path.isfile(p)), None))
    ap.add_argument("--raw", help="also keep Chrome's full-colour screenshot here (to compare palettes)")
    args = ap.parse_args()
    if not args.chrome or not os.path.isfile(args.chrome):
        sys.stderr.write("ERROR: Chrome/Edge not found; pass --chrome PATH\n")
        return 1

    date = f"{book.PUBLISHED.day} {book.PUBLISHED.strftime('%B')} {book.PUBLISHED.year}"
    html = PAGE.format(
        w=WIDTH, h=HEIGHT,
        emblem=book.emblem("large"),
        title=book.attr(book.SHORT),
        subtitle=book.attr(book.SUBTITLE),
        author=book.attr(book.AUTHOR.upper()),
        date=book.attr(date.upper()),
    )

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
        # 256 colours with dithering, as for the other books' cards. Median cut alone
        # spends its colours on the dark gradient and mutes the small orange square, so
        # the palette is its 249 colours plus the seven colours of the cover sheet.
        base = img.quantize(256 - len(CARD_COLOURS), method=Image.Quantize.MEDIANCUT)
        palette = base.getpalette()[:3 * (256 - len(CARD_COLOURS))]
        for hexc in CARD_COLOURS:
            palette += [int(hexc[i:i + 2], 16) for i in (1, 3, 5)]
        pal_img = Image.new("P", (1, 1))
        pal_img.putpalette(palette)
        img.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG).save(OUT, optimize=True)
    print(f"wrote {os.path.relpath(OUT, book.SITE_ROOT)} ({os.path.getsize(OUT) / 1024:.1f} KB, {WIDTH}x{HEIGHT})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
