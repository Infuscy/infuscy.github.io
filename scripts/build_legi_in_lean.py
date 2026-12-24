"""Copies the results page of lean-romanian-law into legi-in-lean/ and makes it fit this site.

    python scripts/build_legi_in_lean.py [--src C:/GIT/lean-romanian-law/docs]

The page and its data are made upstream (scripts/site.py there); edit them there, then run this again.
What changes here: styles and script in files of their own (the CSP allows no inline script), the system's
fonts instead of Google's, no language kept in localStorage (privacy.html says what the site stores), the
site's head and link home, and the AI transparency note under the title. Any piece of the upstream page that
this script expects and does not find stops it.
"""
import argparse
import pathlib
import re
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "legi-in-lean"
DATA = ("findings.js", "broken.js", "acts.js")
PUBLISHED = MODIFIED = "2026-12-24"
TITLE = "Legile României în Lean"
SUBTITLE = "52 de rezultate ciudate, demonstrate"
DESCRIPTION = ("Ce iese când citești legile României cuvânt cu cuvânt: 52 de rezultate ciudate scrise ca teoreme și "
               "demonstrate în Lean, plus 464 de trimiteri la texte de lege care nu mai există, găsite în 3.472 de acte.")

HEAD = """---
layout: null
title: "%(title)s"
description: "%(description)s"
img: legi-in-lean.png
date_published: %(published)s
date_modified: %(modified)s
feed_category: Analiză juridică
---
<!DOCTYPE html>
<html lang="ro" data-l="ro">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'self'; form-action 'none'; object-src 'none'">
<meta name="referrer" content="strict-origin-when-cross-origin">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#1d5c9e" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#123d6b" media="(prefers-color-scheme: dark)">
<title>%(title)s: %(subtitle)s</title>
<meta name="description" content="{{ page.description | xml_escape }}">
<meta name="author" content="{{ site.meta_author }}">
<link rel="canonical" href="{{ site.url }}/legi-in-lean/">
<link rel="icon" href="/img/profile.png">
<link rel="alternate" type="application/rss+xml" title="{{ site.title }} — RSS" href="{{ site.url }}/feed.xml">
<meta property="og:site_name" content="{{ site.title }}">
<meta property="og:type" content="article">
<meta property="og:locale" content="ro_RO">
<meta property="og:title" content="%(title)s: %(subtitle)s">
<meta property="og:description" content="{{ page.description | xml_escape }}">
<meta property="og:url" content="{{ site.url }}/legi-in-lean/">
<meta property="og:image" content="{{ site.url }}/img/portfolio/{{ page.img }}">
<meta property="og:image:width" content="960">
<meta property="og:image:height" content="540">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="%(title)s: %(subtitle)s">
<meta name="twitter:description" content="{{ page.description | xml_escape }}">
<meta name="twitter:image" content="{{ site.url }}/img/portfolio/{{ page.img }}">
<link rel="stylesheet" href="/legi-in-lean/page.css">
{%% include structured_data.html %%}
</head>
"""

NOTE = """<p class="nota-ai" data-t="ro"><strong>Transparență:</strong> textele, transcrierea legilor în Lean și verdictele sunt făcute de Claude, un sistem de inteligență artificială. Lean a verificat demonstrațiile, dar niciun jurist nu a revizuit rezultatele. Nu este consultanță juridică. Publicat de {% endraw %}{{ site.meta_author }}{% raw %} (<a href="/#contact">contact</a>).</p>
<p class="nota-ai" data-t="en"><strong>Transparency:</strong> the texts, the transcription of the laws into Lean and the verdicts were made by Claude, an AI system. Lean checked the proofs, but no lawyer has reviewed the results. This is not legal advice. Published by {% endraw %}{{ site.meta_author }}{% raw %} (<a href="/#contact">contact</a>).</p>
<noscript><p>Rezultatele și tabelele au nevoie de JavaScript. / The findings and tables need JavaScript.</p></noscript>
"""
CSS = """
/* added by scripts/build_legi_in_lean.py */
.hero .nota-ai{font-size:15px;line-height:1.5;padding:12px 14px;border:1px solid #ffffff80;border-radius:4px}
"""


def swap(text, old, new, what):
    if text.count(old) != 1:
        raise SystemExit(f"upstream page changed: {what} found {text.count(old)} times, expected once")
    return text.replace(old, new)


def cut(text, pattern, what):
    found = re.findall(pattern, text, re.S)
    if len(found) != 1:
        raise SystemExit(f"upstream page changed: {what} found {len(found)} times, expected once")
    return found[0]


def main(src):
    page = (src / "index.html").read_text(encoding="utf-8")
    css = cut(page, r"<style>\n(.*?)</style>", "the styles")
    script = cut(page, r"<script>\n(.*?)</script>", "the script")
    body = cut(page, r"</head>\n(<body>.*</html>)", "the body")

    css = css.replace('Commissioner,"Segoe UI",sans-serif', 'system-ui,"Segoe UI",Roboto,sans-serif')
    css = css.replace("Literata,Georgia,serif", 'Georgia,"Times New Roman",serif').replace('"JetBrains Mono",Consolas', "Consolas,ui-monospace")

    script = swap(script, "let store = null; try { store = localStorage.getItem('lang') } catch {}\n", "", "reading the stored language")
    script = swap(script, "l: store === 'en' ? 'en' : 'ro'", "l: 'ro'", "using the stored language")
    script = swap(script, " try { localStorage.setItem('lang', S.l) } catch {}", "", "storing the language")

    body = swap(body, f"<script>\n{cut(page, r'<script>\n(.*?)</script>', 'the script')}</script>", '<script src="page.js"></script>', "the script")
    body = swap(body, "<nav>\n", '<nav>\n<a href="/">← Febuse</a>\n', "the menu")
    intro = cut(body, r'(<p data-t="en">This is one of \d+ strange results.*?</p>\n)', "the introduction")
    body = swap(body, intro, intro + NOTE, "the introduction")

    html = HEAD % dict(title=TITLE, subtitle=SUBTITLE, description=DESCRIPTION, published=PUBLISHED, modified=MODIFIED)
    html += "{% raw %}" + body + "\n{% endraw %}\n"

    # What the rest of the site promises, and numbers repeated here and on the home card.
    for name, text in (("index.html", html), ("page.css", css), ("page.js", script)):
        for bad in ("fonts.googleapis", "fonts.gstatic", "localStorage", "claude:search", "Infuscy/lean-romanian-law"):
            if bad in text:
                raise SystemExit(f"{name} still holds {bad}")
    card = (ROOT / "_includes" / "civic.html").read_text(encoding="utf-8")
    broken = (src / "broken.js").read_text(encoding="utf-8")
    counts = {"findings": len(re.findall(r'^\{"id":', (src / "findings.js").read_text(encoding="utf-8"), re.M)),
              "real errors": broken.count(',"stale",')}
    for what, n in counts.items():
        for where, text in (("this script", DESCRIPTION), ("_includes/civic.html", card)):
            if str(n) not in text:
                raise SystemExit(f"{n} {what}: {where} says otherwise")

    OUT.mkdir(exist_ok=True)
    for name, text in (("index.html", html), ("page.css", css + CSS), ("page.js", script)):
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    for name in DATA:
        shutil.copyfile(src / name, OUT / name)
    print("legi-in-lean/:", ", ".join(f"{p.name} {p.stat().st_size // 1024} KB" for p in sorted(OUT.iterdir())), counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, default=pathlib.Path("C:/GIT/lean-romanian-law/docs"))
    main(ap.parse_args().src)
