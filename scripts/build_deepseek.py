#!/usr/bin/env python3
"""Build the web edition of HOW DEEPSEEK WORKS for infuscy.github.io.

Source: the book's repository (C:/GIT/DeepSeekBook, private on GitHub), copied into
deepseek/ on 23 December 2026, as 1c3b859 plus the corrections of 23 December, which
weren't committed yet:

    chapters/[0-9][0-9]-*.md, appendices/[A-F]-*.md, outline.md, sources/catalogue.md
    sources/references.bib           served as it is
    figures/*.svg                    the figures (chapters/figures/ in the book)
    How-DeepSeek-Works.pdf           the PDF (dist/how-deepseek-works.pdf in the book)

To bring in a newer edition, copy those files again, delete the figures the book no
longer uses (the audit names them), and set EDITION, EDITION_NOTE and TRANSPARENCY. Then
run scripts/make_deepseek_card.py too: the share image shows the edition's date.

Each chapter and appendix becomes one reader page in deepseek/:

    ch01.html … ch31.html            "1. The model you're going to build" …
    appendix-a.html … appendix-f.html  the six appendices
    outline.html, sources.html       the outline and the source catalogue, outside the
                                     reading order: no previous/next, not in the contents

plus deepseek/index.html (cover and contents, with Jekyll front matter so the book is
in feed.xml and the sitemap) and _data/deepseek_pages.json (the page list the sitemap
reads). deepseek/book.css is hand-written; this script never touches it.

The text is never rewritten, only marked up for reading:
  * the chapter H1 ("7. Smaller entries: …")  -> kicker "Chapter 7 · Part II · A smaller
    memory" and an H1 without the number
  * the italic opening line                    -> the chapter's draft/date note
  * the first paragraph                        -> the lede
  * each image + its italic "Figure 7.3. …"   -> a <figure> plate, the number set as a
    label and the SVG kept as white paper in both colour schemes
  * each table                                 -> a .table-wrap; four columns or fewer stack
    into cards on phones, wider tables scroll; every cell carries its data-label
  * <strong>reported / in the code / calculated / comparable / not public</strong> and
    cells that begin with those words            -> the book's evidence chips (.ev-*)
  * "Status: …" paragraphs                     -> a labelled status line
  * every H2 section                           -> a .chapter-sec.sec-* section; "The
    blueprint page" becomes the blueprint sheet (.blueprint), and an "In this chapter"
    list links all its H2s
  * links between the book's files              -> the page URLs, and the served .bib.
    Nothing links to the book's repository: it is private, so readers would get a 404
  * a chapter's file name as link text (outline)  -> "Chapter 7"
  * cross-page fragments                       -> verified against the target page's ids

Every page sits in a part (data-part on <body>), which sets its accent: the colours of
the route figure in the edition of 20 December — Start and the service/release parts
orange, Foundations grey, the two model-design parts blue, the two training parts green,
appendices (and the outline and sources) brown.
Pages share deepseek/book.css and /js/reader-font.js (the A−/A+ buttons); the cover also
loads /js/deepseek-toc.js for its contents filter. CSP is script-src 'self' and
style-src 'self': the pages carry no inline scripts or styles.

Usage:
    py scripts/build_deepseek.py [--src "C:/GIT/DeepSeekBook"]

--src reads the text from another copy of the book; figures, .bib and PDF always come
from deepseek/.

Requires Python 3 + the `markdown` package (pip install markdown).
"""
import argparse
import datetime
import html as htmlmod
import json
import os
import re
import sys
import unicodedata

try:
    import markdown
except ImportError:  # pragma: no cover
    sys.stderr.write("ERROR: the `markdown` package is required (pip install markdown)\n")
    sys.exit(1)

SITE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BOOK_DIR = os.path.join(SITE_ROOT, "deepseek")
FIG_DIR = os.path.join(BOOK_DIR, "figures")
DATA_JSON = os.path.join(SITE_ROOT, "_data", "deepseek_pages.json")
PDF_NAME = "How-DeepSeek-Works.pdf"

SITE_URL = "https://infuscy.github.io"
BASE = "/deepseek/"
SHORT = "How DeepSeek Works"
SUBTITLE = "A blueprint of DeepSeek-V4.1-Flash-1214"
AUTHOR = "Buse Florin-Emilian"
PUBLISHED = datetime.date(2026, 12, 20)  # first on the site: feed.xml keeps this date
EDITION = datetime.date(2026, 12, 23)    # of the book's text, shown on the cover
WORDS_PER_MINUTE = 230

# The parts are the book's own (its Figure 1.3). The glosses and the accents come from the
# route figure of the 20 December edition: Start and the service/release parts orange,
# Foundations grey, model design blue, training green.
PARTS = [
    ("start", "Start", "Start",
     "The cache, the map, and how to read the book.", [1]),
    ("foundations", "Part I. Foundations", "Part I · Foundations",
     "Networks, tokens, attention, machines and parallelism.", [2, 3, 4, 5, 6]),
    ("memory", "Part II. A smaller memory", "Part II · A smaller memory",
     "Smaller entries, fewer entries, half the network, shared stores, fewer bits.", [7, 8, 9, 10, 11]),
    ("network", "Part III. The rest of the network", "Part III · The rest of the network",
     "Experts, the four-copy stream, Engram, images and the count.", [12, 13, 14, 15, 16]),
    ("pretraining", "Part IV. Pre-training", "Part IV · Pre-training",
     "Data, optimisers, kernels, many GPUs, the 45T-token run.", [17, 18, 19, 20, 21]),
    ("posttraining", "Part V. Post-training", "Part V · Post-training",
     "Prompt format, rewards, the post-training recipe, agents at scale.", [22, 23, 24, 25]),
    ("serving", "Part VI. Serving", "Part VI · Serving",
     "Request path, persistent cache, DSpark drafting ahead.", [26, 27, 28]),
    ("release", "Part VII. The 1214 release", "Part VII · The 1214 release",
     "Measuring, what changed, the build plan.", [29, 30, 31]),
    ("appendices", "Appendices", "Appendices",
     "Reference tables: the configuration, worked numbers, formats, symbols, gaps and outside evaluations.", []),
]
PART_BY_KEY = {p[0]: p for p in PARTS}
APPENDICES = [
    ("A", "config.json, field by field", "appendix-a.html"),
    ("B", "Worked numbers", "appendix-b.html"),
    ("C", "Number formats", "appendix-c.html"),
    ("D", "Symbols and glossary", "appendix-d.html"),
    ("E", "What isn't public", "appendix-e.html"),
    ("F", "Outside evaluations", "appendix-f.html"),
]
APPENDIX_BY_LETTER = {a[0]: a for a in APPENDICES}

# The book's own reference files, on the site because its repository is private.
REFERENCES = [
    ("Outline", "outline.md", "outline.html"),
    ("Sources", "sources/catalogue.md", "sources.html"),
]
BIB_NAME = "sources/references.bib"

# Evidence labels of the book (chapter 1, "What is known, and how").
EV_CLASS = {
    "reported": "ev-reported",
    "in the code": "ev-code",
    "calculated": "ev-calculated",
    "comparable": "ev-comparable",
    "not public": "ev-gap",
}

# Voluntary AI transparency note (EU AI Act art. 50; see CLAUDE.md, Compliance): on every
# page's footer and on the cover with the article reference. Who wrote what follows the
# book's README and the co-author lines of its commits (b0428cd, 0ee3d12, 3bb0859); who
# reviewed and corrected it, the co-author line of af0e8b8; who reworked the style of
# chapters 7–20, the log of the session of 22 December 2026 that did so. The checks are the
# ones its outline describes. It does not claim a human checked the facts.
TRANSPARENCY = (
    "<strong>Transparency:</strong> this book was written with AI. Claude Opus 5.5 wrote "
    "chapters 7–20 and 31; Claude Opus 5.6 wrote chapters 1–6 and 21–30 and the appendices, "
    "then reviewed the whole book, corrected errors in it and reworked the style of chapters "
    "7–20. Scripts compared the numbers, the quoted words and the links with DeepSeek’s "
    "released files and with saved copies of the sources. The author directed the work and "
    "holds editorial responsibility: "
    "Buse Florin-Emilian (<a href=\"/#contact\">contact</a>)."
)
TRANSPARENCY_COVER = (TRANSPARENCY + " A transparency statement under Article 50 of "
                      "Regulation (EU) 2024/1689 (the AI Act).")
EDITION_NOTE = (
    "Independent and unaffiliated with DeepSeek. A complete first draft, corrected on "
    "22 and 23 December 2026, and not a peer-reviewed publication. The outside pages it cites were "
    "read between 14 and 22 December 2026."
)

COVER_DESCRIPTION = (
    "A blueprint of DeepSeek-V4.1-Flash-1214 in 31 chapters and six appendices: the cache, "
    "compressed attention, experts, training and serving, with every value marked for its evidence."
)
BLURB_1 = (
    "DeepSeek-V4.1-Flash-1214 is a language model that reads text and pictures, writes text, "
    "and can hold 1,048,576 tokens in mind at once. It has 40 layers, 384 experts in each, and "
    "763.2 billion parameters; for every token it reads or writes, it uses only a small part of them."
)
BLURB_2 = (
    "This book takes that design apart: what DeepSeek reports, what its released files show, "
    "what can be calculated from them, and what isn’t public. Thirty-one chapters and six "
    "appendices follow the model from one stored entry to the training run, the serving path "
    "and the 1214 release, with 93 original figures and a build plan at the end."
)

IMAGE_ALT = (
    "How DeepSeek Works: the title on a dark blueprint grid, beside a five-by-five grid of "
    "cells with one orange square"
)

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "font-src 'self'; base-uri 'self'; form-action 'none'; object-src 'none'; connect-src 'self'")

# ----------------------------------------------------------------- small helpers


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read().replace("\r\n", "\n").replace("\r", "\n")


def attr(s):
    return htmlmod.escape(str(s), quote=True)


def plain(s):
    s = re.sub(r"<script\b.*?</script>|<style\b.*?</style>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return htmlmod.unescape(re.sub(r"\s+", " ", s)).strip()


def word_count(html):
    return len(plain(html).split())


def minutes(words):
    return max(1, int(round(words / WORDS_PER_MINUTE)))


def reading_time(total_min):
    if total_min >= 60:
        return f"about {total_min // 60} h {total_min % 60:02d} min"
    return f"about {total_min} min"


def description(text, limit=155):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:—-") + "…"
    return text


def date_text(d):
    return f"{d.day} {d.strftime('%B')} {d.year}"


def nav_title(page):
    if page["kind"] == "reference":
        return page["kicker"]
    if page["kind"] == "chapter":
        return f"Chapter {page['num']} · {page['name']}"
    return f"Appendix {page['num']} · {page['name']}"


# ----------------------------------------------------------------- the emblem
# "One square is 890 bytes": Figure 1.1 of the book draws four caches to one scale, the
# last a single orange square. The emblem is that grid: a technical plate of outlined
# cells, dimension ticks at the corners, and the one orange unit at its centre. The mark
# in the top bar is the same drawing at 3 × 3. CSS colours it; the home card repeats it.

def emblem(variant="large", cls=None):
    if variant == "mark":
        return (
            f'<svg class="{cls or "mark"}" viewBox="0 0 24 24" aria-hidden="true" focusable="false">'
            '<rect class="ds-frame" x="2.5" y="2.5" width="19" height="19" rx="1.4"/>'
            '<path class="ds-grid" d="M2.5 8.833h19M2.5 15.167h19M8.833 2.5v19M15.167 2.5v19"/>'
            '<rect class="ds-unit" x="8.833" y="8.833" width="6.334" height="6.334"/>'
            '</svg>'
        )
    return (
        f'<svg class="{cls or "emblem"}" viewBox="0 0 120 120" aria-hidden="true" focusable="false">'
        '<path class="ds-tick" d="M15 8V1M15 1H8M105 8V1M105 1h7M15 112v7M15 119H8M105 112v7M105 119h7"/>'
        '<rect class="ds-frame" x="15" y="15" width="90" height="90" rx="3"/>'
        '<path class="ds-grid" d="M33 15v90M51 15v90M69 15v90M87 15v90M15 33h90M15 51h90M15 69h90M15 87h90"/>'
        '<rect class="ds-unit" x="51" y="51" width="18" height="18"/>'
        '</svg>'
    )


# ----------------------------------------------------------------- sources → pages

def collect_pages(src_root):
    ch_dir = os.path.join(src_root, "chapters")
    app_dir = os.path.join(src_root, "appendices")
    pages = []
    for n in range(1, 32):
        hits = sorted(f for f in os.listdir(ch_dir) if re.match(rf"^{n:02d}-.*\.md$", f))
        if len(hits) != 1:
            raise SystemExit(f"ERROR: expected one chapter {n:02d} in {ch_dir}, found {hits}")
        raw = read(os.path.join(ch_dir, hits[0]))
        first = raw.splitlines()[0]
        m = re.match(rf"^# {n}\.\s+(.+)$", first)
        name = m.group(1).strip() if m else first.lstrip("# ").strip()
        part = next(p[0] for p in PARTS if n in p[4])
        pages.append({
            "kind": "chapter", "num": str(n), "name": name, "file": f"ch{n:02d}.html",
            "part": part, "kicker": f"Chapter {n}", "src": os.path.join(ch_dir, hits[0]),
        })
    for letter, name, file in APPENDICES:
        hits = sorted(f for f in os.listdir(app_dir) if re.match(rf"^{letter}-.*\.md$", f))
        if len(hits) != 1:
            raise SystemExit(f"ERROR: expected one appendix {letter} in {app_dir}, found {hits}")
        raw = read(os.path.join(app_dir, hits[0]))
        first = raw.splitlines()[0]
        m = re.match(rf"^# Appendix {letter}\.\s+(.+)$", first)
        if not m:
            raise SystemExit(f"ERROR: unexpected appendix title: {first!r}")
        pages.append({
            "kind": "appendix", "num": letter, "name": m.group(1).strip(), "file": file,
            "part": "appendices", "kicker": f"Appendix {letter}",
            "src": os.path.join(app_dir, hits[0]),
        })
    for label, name, file in REFERENCES:
        path = os.path.join(src_root, *name.split("/"))
        pages.append({
            "kind": "reference", "num": "", "name": read(path).splitlines()[0].lstrip("# ").strip(),
            "file": file, "part": "appendices", "kicker": label, "src": path,
        })
    return pages


def split_title(raw, page):
    lines = raw.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise SystemExit(f"ERROR: no H1 in {page['src']}")
    return "\n".join(lines[1:]).lstrip("\n")


# ----------------------------------------------------------------- links

REFERENCE_LINKS = {os.path.basename(name): file for _label, name, file in REFERENCES}
REFERENCE_LINKS[os.path.basename(BIB_NAME)] = BIB_NAME


def rewrite_links(text, where, warnings):
    """Point every local Markdown link at its web page, or at the served bibliography.

    Images are protected first: some alt texts contain square brackets. External links
    and same-page #fragments are left alone (the renderer gives headings the same slugs).
    """
    images = []

    def protect(m):
        images.append(m.group(0))
        return f"@@DEEPSEEK_IMG_{len(images) - 1}@@"

    # Greedy up to the last ](figures/...): one alt text (Figure 24.1) contains [brackets].
    text = re.sub(r"!\[(.*)\]\((figures/[^)\s]+)\)", protect, text)

    def repl(m):
        label, target = m.group(1), m.group(2)
        if target.startswith(("http://", "https://", "mailto:", "data:", "#")):
            return m.group(0)
        path_part, _, frag = target.partition("#")
        name = os.path.basename(path_part)
        suffix = ("#" + frag) if frag else ""
        mm = re.match(r"^(\d{2})-.*\.md$", name)
        if mm:
            if label == path_part:
                label = f"Chapter {int(mm.group(1))}"
            return f"[{label}](ch{mm.group(1)}.html{suffix})"
        mm = re.match(r"^([A-F])-.*\.md$", name)
        if mm:
            return f"[{label}](appendix-{mm.group(1).lower()}.html{suffix})"
        if name in REFERENCE_LINKS:
            return f"[{label}]({REFERENCE_LINKS[name]}{suffix})"
        warnings.append(f"{where}: local link left as written: {target}")
        return m.group(0)

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", repl, text)
    for i, image in enumerate(images):
        text = text.replace(f"@@DEEPSEEK_IMG_{i}@@", image)
    return text


# ----------------------------------------------------------------- subscripts
# The source writes subscripts as *y*_t, *x*_(k−1), *z*_{b,j}, *y*_<t. Python-Markdown
# treats the underscore as the start of an emphasis span (or an attr_list attribute),
# eating the italic and the underscore; the book's own compiled HTML has the same flaw.
# Escaping just that underscore before the conversion keeps the intended text. Code
# spans and fenced blocks are left alone.

def escape_subscripts(text):
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        for j, seg in enumerate(re.split(r"(`+[^`]*`+)", part)):
            if j % 2 == 1:
                out.append(seg)
            else:
                out.append(re.sub(r"\*(_)(?=[A-Za-z0-9<{(])", r"*\\_", seg))
    return "".join(out)


# ----------------------------------------------------------------- figures and tables

SVG_SIZE_CACHE = {}
FIG_RE = re.compile(
    r'<p><img alt="([^"]*)" src="(figures/[^"]+)"\s*/></p>\s*<p><em>([^\n]*?)</em></p>'
)
IMGP_RE = re.compile(r'<p><img alt="([^"]*)" src="(figures/[^"]+)"\s*/></p>')


def svg_size(src):
    if src in SVG_SIZE_CACHE:
        return SVG_SIZE_CACHE[src]
    path = os.path.join(BOOK_DIR, src.replace("/", os.sep))
    dims = None
    if os.path.isfile(path):
        head = read(path)[:2000]
        vb = re.search(r'viewBox="\s*([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)\s*"', head)
        if vb:
            dims = (int(round(float(vb.group(3)))), int(round(float(vb.group(4)))))
    SVG_SIZE_CACHE[src] = dims
    return dims


def figure_replace(body, page, warnings):
    def repl(m):
        alt, src, caption = m.group(1), m.group(2), m.group(3)
        stem = os.path.splitext(os.path.basename(src))[0]
        mm = re.match(r"^(\d+)-(\d+)", stem)
        fid = f"fig-{mm.group(1)}-{mm.group(2)}" if mm else "fig-" + re.sub(r"[^a-z0-9]+", "-", stem)
        if not os.path.isfile(os.path.join(BOOK_DIR, "figures", os.path.basename(src))):
            warnings.append(f"{page['file']}: missing figure {src}")
        dims = svg_size(src)
        size = f' width="{dims[0]}" height="{dims[1]}"' if dims else ""
        cap = re.sub(r"^(Figure\s+[\d.]+\.)\s*", r'<span class="fig-no">\1</span> ', caption, count=1)
        return (
            f'<figure class="fig" id="{fid}"><div class="fig-plate">'
            f'<img src="{src}" alt="{alt}"{size} loading="lazy" decoding="async"></div>'
            f'<figcaption>{cap}</figcaption></figure>'
        )

    return FIG_RE.sub(repl, body)


def table_replace(body, page):
    counter = {"n": 0}
    wraps = []

    def wrap(inner, labels):
        counter["n"] += 1
        wide = len(labels) >= 5

        def row(m):
            cells = []

            def cell(cm):
                idx = len(cells)
                attrs, content = cm.group(1), cm.group(2)
                label = labels[idx] if idx < len(labels) else ""
                cells.append(1)
                return f'<td{attrs} data-label="{attr(label)}">{content}</td>'

            new = re.sub(r"<td([^>]*)>(.*?)</td>", cell, m.group(1), flags=re.S)
            return f"<tr>{new}</tr>"

        inner = re.sub(r"<tr>(.*?)</tr>", row, inner, flags=re.S)
        cls = "table-wrap table-scroll" if wide else "table-wrap"
        if wide:
            opening = f'<div class="{cls}" role="region" aria-label="Table {counter["n"]}" tabindex="0">'
        else:
            opening = f'<div class="{cls}">'
        return opening + f"<table>{inner}</table></div>"

    def repl(m):
        inner = m.group(1)
        # Python-Markdown turns `---:` columns into style="text-align: right;". Inline
        # styles are barred by the site's style-src 'self' CSP, so use classes instead.
        inner = re.sub(
            r'\s+style="text-align:\s*(left|right|center);?"',
            lambda sm: f' class="ta-{sm.group(1)[0]}"',
            inner,
        )
        inner = re.sub(r"<th(?![^>]*\bscope=)([ >])", r'<th scope="col"\1', inner)
        labels = [plain(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", inner, re.S)]
        out = wrap(inner, labels)
        wraps.append(out)
        return out

    body = re.sub(r"<table>(.*?)</table>", repl, body, flags=re.S)
    return body


# ----------------------------------------------------------------- evidence labels

STRONG_EV_RE = re.compile(
    r"<strong>(reported|in the code|calculated|comparable|not public)</strong>", re.I
)
CELL_EV_RE = re.compile(
    r"(<td[^>]*>)(In the code|Reported|Calculated|Comparable|Not public)(?=[,;.<]|$)"
)


def evidence_replace(body):
    body = STRONG_EV_RE.sub(
        lambda m: f'<strong class="ev {EV_CLASS[m.group(1).lower()]}">{m.group(1)}</strong>', body
    )
    body = CELL_EV_RE.sub(
        lambda m: f'{m.group(1)}<span class="ev {EV_CLASS[m.group(2).lower()]}">{m.group(2)}</span>',
        body,
    )
    body = re.sub(
        r"<p>Status: ",
        '<p class="status-note"><span class="status-cap">Status:</span> ',
        body,
    )
    return body


# ----------------------------------------------------------------- chapters

KIND_BY_HEADING = {
    "The problem": "problem",
    "How it works": "how",
    "The blueprint page": "blueprint",
    "The reader's check": "check",
    "What isn't public": "gaps",
    "What this chapter leaves out": "gaps",
    "Next": "next",
    "Sources": "sources",
}


def markup_body(body, page, warnings):
    """Reading markup only. Returns (preamble, sections html, in-book list, figure count)."""
    # Figures first: images and their italic captions become plates.
    body = figure_replace(body, page, warnings)
    n_figs = len(re.findall(r'<figure class="fig"', body))
    if body.count("<img ") != n_figs:
        warnings.append(f"{page['file']}: {body.count('<img ')} images but {n_figs} figures")
    # Tables (after figures, so captions are not confused with table notes).
    body = table_replace(body, page)
    # Evidence labels and status lines.
    body = evidence_replace(body)

    # The opening italic line is the draft/date note; the next paragraph is the lede.
    body = body.lstrip("\n")
    if body.startswith("<p><em>"):
        body = '<p class="chapter-meta"><em>' + body[len("<p><em>"):]
        close = body.find("</p>")
        nxt = body.find("<p>", close)
        if nxt != -1:
            body = body[:nxt] + '<p class="lede">' + body[nxt + 3:]
    elif page["kind"] == "reference" and body.startswith("<p>"):
        body = '<p class="lede">' + body[3:]
    else:
        warnings.append(f"{page['file']}: no italic opening line")

    words = word_count(body)

    # Split into the preamble and one section per H2; "The blueprint page" is a sheet.
    chunks = re.split(r"(?=<h2 id=\")", body)
    preamble = chunks[0]
    sections, toc = [], []
    for chunk in chunks[1:]:
        m = re.match(r'<h2 id="([^"]+)">(.*?)</h2>', chunk, re.S)
        if not m:
            warnings.append(f"{page['file']}: an H2 could not be parsed")
            preamble += chunk
            continue
        hid, raw_head = m.group(1), m.group(2)
        text = plain(raw_head)
        kind = KIND_BY_HEADING.get(text, "other")
        classes = f"chapter-sec sec-{kind}" + (" blueprint" if kind == "blueprint" else "")
        sections.append(f'<section class="{classes}" aria-labelledby="{hid}">\n{chunk.rstrip()}\n</section>')
        if kind != "next":
            toc.append((hid, text))

    in_book = ""
    if toc and "<strong>Contents</strong>" not in preamble:  # the catalogue has its own list
        items = "".join(
            f'<li><a href="#{hid}"><span class="ib-n">{i + 1:02d}</span> <span class="ib-name">{attr(text)}</span></a></li>'
            for i, (hid, text) in enumerate(toc)
        )
        cap = "On this page" if page["kind"] == "reference" else "In this chapter"
        in_book = (
            f'<nav class="in-book" aria-label="{cap}"><p class="in-book-cap">{cap}</p>'
            f"<ol>{items}</ol></nav>"
        )
    body_html = preamble.rstrip() + "\n" + in_book + "\n" + "\n".join(sections)
    return body_html, words, len(toc), n_figs


# ----------------------------------------------------------------- templates

HEAD = """<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{csp}">
<meta name="referrer" content="strict-origin-when-cross-origin">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#eef3f9" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0b1624" media="(prefers-color-scheme: dark)">
<title>{title}</title>
<meta name="description" content="{desc}">
<meta name="author" content="{author}">
<link rel="canonical" href="{url}">
<link rel="icon" href="/img/profile.png">
<link rel="alternate" type="application/rss+xml" title="Febuse — RSS" href="{site}/feed.xml">
<meta property="og:site_name" content="Febuse">
<meta property="og:type" content="{og_type}">
<meta property="og:locale" content="en_US">
<meta property="og:title" content="{og_title}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{site}/img/social-card-deepseek.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{image_alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{og_title}">
<meta name="twitter:description" content="{desc}">
<meta name="twitter:image" content="{site}/img/social-card-deepseek.png">
<link rel="stylesheet" href="/deepseek/book.css">"""

FONT_CONTROLS = (
    '<span class="font-controls"><button class="font-btn" id="fontDown" type="button" '
    'title="Smaller text" aria-label="Decrease font size">A−</button>'
    '<button class="font-btn" id="fontUp" type="button" title="Larger text" '
    'aria-label="Increase font size">A+</button></span>'
)

TOPBAR = """<a class="skip-link" href="#text">Skip to the text</a>
<header class="topbar">
  <a class="topbar-book" href="/deepseek/" aria-label="How DeepSeek Works">{mark}<span><span class="tb-pre">How </span>DeepSeek Works</span></a>
  {controls}
</header>"""

FOOTER = """<footer class="book-foot">
  <p class="foot-note">{transparency}</p>
  <p class="foot-links"><a href="/deepseek/">Contents</a> · <a href="/">Febuse</a> · <a href="/privacy/">Privacy</a></p>
</footer>"""


def head_html(title, desc, url, og_type):
    return HEAD.format(
        csp=CSP, title=attr(title), desc=attr(desc), author=AUTHOR, url=url, site=SITE_URL,
        og_type=og_type, og_title=attr(title), image_alt=attr(IMAGE_ALT),
    )


def chapter_head(page):
    if page["kind"] == "reference":
        return (
            '<header class="chapter-head">\n'
            '<p class="kicker"><span class="kicker-chap">Reference</span>'
            '<span class="kicker-sep" aria-hidden="true"> · </span>'
            f'<a class="kicker-part" href="index.html">{SHORT}</a></p>\n'
            f'<h1>{attr(page["name"])}</h1>\n'
            '</header>'
        )
    part = PART_BY_KEY[page["part"]]
    part_label = part[2]
    facts = []
    if page.get("figures"):
        facts.append(f'{page["figures"]} figure{"s" if page["figures"] != 1 else ""}')
    facts.append(f'{minutes(page["words"])} min read')
    return (
        '<header class="chapter-head">\n'
        f'<p class="kicker"><span class="kicker-chap">{page["kicker"]}</span>'
        f'<span class="kicker-sep" aria-hidden="true"> · </span>'
        f'<a class="kicker-part" href="index.html#part-{page["part"]}">{attr(part_label)}</a></p>\n'
        f'<h1>{attr(page["name"])}</h1>\n'
        f'<p class="chapter-facts">{" · ".join(facts)}</p>\n'
        '</header>'
    )


def render_page(page, body, prev_page, next_page):
    title = f"{nav_title(page)} — {SHORT}"
    url = f"{SITE_URL}{BASE}{page['file']}"
    head = head_html(title, page["desc"], url, "article")
    rel = ""
    if prev_page:
        rel += f'\n<link rel="prev" href="{prev_page["file"]}">'
    if next_page:
        rel += f'\n<link rel="next" href="{next_page["file"]}">'

    def pager_link(p, cls, direction):
        if not p:
            return f'<span class="{cls} pager-empty"></span>'
        return (
            f'<a class="{cls}" href="{p["file"]}" rel="{direction}">'
            f'<span class="pager-dir">{"Previous" if direction == "prev" else "Next"}</span>'
            f' <span class="pager-title">{attr(nav_title(p))}</span></a>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
{head}{rel}
</head>
<body class="{'page-appendix page-reference' if page['kind'] == 'reference' else 'page-' + page['kind']}" data-part="{page['part']}">
{TOPBAR.format(mark=emblem("mark"), controls=FONT_CONTROLS)}
<main id="text" class="book-text">
{chapter_head(page)}
{body}
</main>
<nav class="pager" aria-label="Pages">
  {pager_link(prev_page, "pager-prev", "prev")}
  <a class="pager-toc" href="/deepseek/">Contents</a>
  {pager_link(next_page, "pager-next", "next")}
</nav>
{FOOTER.format(transparency=TRANSPARENCY)}
<script src="/js/reader-font.js"></script>
</body>
</html>
"""


def toc_rows(pages):
    out = []
    for p in pages:
        out.append(
            f'<li data-part="{p["part"]}"><a class="toc-row" href="{p["file"]}">'
            f'<span class="toc-num">{p["num"]}</span>'
            f' <span class="toc-title">{attr(p["name"])}</span>'
            f'<span class="toc-time">{minutes(p["words"])} min</span></a></li>'
        )
    return "".join(out)


def render_cover(pages, total_words):
    url = f"{SITE_URL}{BASE}"
    title = f"{SHORT} — {SUBTITLE}"
    desc = COVER_DESCRIPTION
    head = head_html(title, desc, url, "book")
    chapters = [p for p in pages if p["kind"] == "chapter"]
    appendices = [p for p in pages if p["kind"] == "appendix"]
    total_min = minutes(total_words)
    n_figs = sum(p["figures"] for p in pages)
    pdf_mb = os.path.getsize(os.path.join(BOOK_DIR, PDF_NAME)) / 1e6
    facts = (
        f'{len(chapters)} chapters · {len(appendices)} appendices · {n_figs} figures · '
        f'{total_words:,} words · {reading_time(total_min)}'
    )

    groups = []
    for key, heading, _kicker, gloss, nums in PARTS:
        if key == "appendices":
            members = appendices
        else:
            members = [p for p in chapters if int(p["num"]) in nums]
        rows = toc_rows(members)
        groups.append(
            f'<div class="toc-group" data-part="{key}">'
            f'<h3 class="toc-group-head" id="part-{key}">'
            f'<span class="toc-group-name">{attr(heading)}</span>'
            f' <span class="toc-group-desc">{attr(gloss)}</span></h3>'
            f'<ol class="toc-rows">{rows}</ol></div>'
        )

    ld = {
        "@context": "https://schema.org",
        "@type": "Book",
        "name": SHORT,
        "alternativeHeadline": SUBTITLE,
        "author": {"@type": "Person", "name": AUTHOR, "url": f"{SITE_URL}/"},
        "datePublished": PUBLISHED.isoformat(),
        "dateModified": EDITION.isoformat(),
        "inLanguage": "en",
        "url": url,
        "bookFormat": "https://schema.org/EBook",
        "isAccessibleForFree": True,
        "genre": "Technical non-fiction",
        "abstract": COVER_DESCRIPTION,
        "hasPart": [
            {"@type": "Chapter", "name": nav_title(p), "url": f"{url}{p['file']}"}
            for p in chapters + appendices
        ],
    }
    ld_json = json.dumps(ld, ensure_ascii=False).replace("</", "<\\/")
    front = (
        f'---\nlayout: null\ntitle: "{SHORT}"\n'
        f'description: "{COVER_DESCRIPTION}"\n'
        f"lang: en\ndate_published: {PUBLISHED.isoformat()}\n"
        f"date_modified: {EDITION.isoformat()}\nfeed_category: Book\n---\n"
    )
    legend_chips = "".join(
        f'<span class="ev {EV_CLASS[k]}">{k}</span>' for k in EV_CLASS
    )
    date_label = date_text(EDITION)
    return front + "{% raw %}" + f"""<!DOCTYPE html>
<html lang="en">
<head>
{head}
<script type="application/ld+json">{ld_json}</script>
</head>
<body class="page-cover" data-part="book">
<a class="skip-link" href="#contents">Skip to the contents</a>
<header class="topbar topbar-cover">
  <a class="topbar-back" href="/">← Febuse</a>
</header>
<div class="cover">
  <div class="cover-inner">
    <p class="cover-eyebrow">A technical book</p>
    {emblem("large", "cover-emblem")}
    <p class="cover-emblem-cap" aria-hidden="true">one square = 890 bytes</p>
    <h1>How DeepSeek Works</h1>
    <p class="cover-sub">A blueprint of DeepSeek-V4.1-Flash-1214</p>
    <p class="cover-byline"><span>{AUTHOR}</span><span class="by-sep" aria-hidden="true"> · </span><span>{date_label}</span></p>
    <dl class="cover-titleblock">
      <div><dt>Edition</dt><dd>Complete first draft · {date_label}</dd></div>
      <div><dt>Scope</dt><dd>{len(chapters)} chapters · {len(appendices)} appendices · {n_figs} original figures</dd></div>
    </dl>
  </div>
</div>
<main id="contents" class="book-text cover-main">
<figure class="legend-plate">
  <blockquote><p>“Every number in the book comes with its origin.”</p></blockquote>
  <p class="legend-chips" aria-hidden="true">{legend_chips}</p>
  <figcaption><a href="ch01.html#what-is-known-and-how">Chapter 1: what is known, and how</a></figcaption>
</figure>
<p class="cover-blurb">{BLURB_1}</p>
<p class="cover-blurb">{BLURB_2}</p>
<p class="cover-actions"><a class="btn-begin" href="ch01.html">Begin reading</a><a class="btn-alt" href="{PDF_NAME}" download>Download PDF <span class="btn-small">{pdf_mb:.1f} MB</span></a></p>
<p class="cover-facts">{facts}</p>
<p class="cover-note" id="transparency">{TRANSPARENCY_COVER}</p>
<p class="cover-note cover-status">{EDITION_NOTE}</p>
<p class="cover-note cover-source">Also here: <a href="outline.html">the outline</a>, with a summary of every chapter and three ways to read the book, <a href="sources.html">the source catalogue</a>, and <a href="{BIB_NAME}" download>the bibliography in BibTeX</a>.</p>
<h2 class="contents-title">Contents</h2>
<div class="toc-filter">
  <label for="tocSearch">Filter the contents</label>
  <input id="tocSearch" type="search" placeholder="Chapter, topic or part…" autocomplete="off">
  <p id="tocEmpty" hidden>No chapter matches that filter.</p>
</div>
{"".join(groups)}
</main>
<footer class="book-foot">
  <p class="foot-links"><a href="/">Febuse</a> · <a href="/privacy/">Privacy</a> · <a href="/feed.xml">RSS</a></p>
</footer>
<script src="/js/deepseek-toc.js" defer></script>
</body>
</html>
""" + "{% endraw %}\n"


# ----------------------------------------------------------------- audit and build

def audit(pages):
    """Every relative href/src must exist, and every #fragment must hit an id."""
    html_files = [p["file"] for p in pages] + ["index.html"]
    docs = {}
    for name in html_files:
        path = os.path.join(BOOK_DIR, name)
        if not os.path.isfile(path):
            return [f"missing generated page {name}"], {}
        docs[name] = read(path)
    ids = {name: set(re.findall(r'\bid="([^"]+)"', text)) for name, text in docs.items()}
    errors = []
    for name, text in docs.items():
        for m in re.finditer(r'\b(href|src)="([^"]+)"', text):
            kind, raw = m.group(1), m.group(2)
            link = htmlmod.unescape(raw)
            if link.startswith(("http://", "https://", "//", "mailto:", "data:", "javascript:", "tel:")):
                continue
            if link.startswith("/") or link.startswith("{{"):
                continue
            target, _, frag = link.partition("#")
            if target == "":
                target = name
            elif target.startswith("figures/") or target.lower().endswith((".pdf", ".bib")):
                if not os.path.isfile(os.path.join(BOOK_DIR, target.replace("/", os.sep))):
                    errors.append(f"{name}: missing {kind} target {link!r}")
                continue
            if target not in docs:
                errors.append(f"{name}: unknown {kind} target {link!r}")
                continue
            if kind == "href" and frag and frag not in ids[target]:
                errors.append(f"{name}: missing anchor {link!r}")
    referenced = set()
    for text in docs.values():
        referenced.update(re.findall(r'src="(figures/[^"]+)"', text))
    on_disk = {"figures/" + f for f in os.listdir(FIG_DIR) if f.endswith(".svg")}
    unused = sorted(on_disk - referenced)
    if unused:
        errors.append(f"unused figures: {', '.join(unused)}")
    return errors, {"ids": ids, "figures": len(referenced)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=BOOK_DIR, help="the book directory holding chapters/ and appendices/")
    args = ap.parse_args()
    src_root = os.path.abspath(args.src)
    os.makedirs(BOOK_DIR, exist_ok=True)

    pages = collect_pages(src_root)
    warnings = []
    md = markdown.Markdown(extensions=["extra", "sane_lists", "toc"])
    total_words = 0
    for page in pages:
        raw = split_title(read(page["src"]), page)
        raw = rewrite_links(raw, page["src"], warnings)
        raw = escape_subscripts(raw)
        md.reset()
        body = md.convert(raw)
        body, words, n_sections, n_figs = markup_body(body, page, warnings)
        page["body"] = body
        page["words"] = words
        page["sections"] = n_sections
        page["figures"] = n_figs
        lede = re.search(r'<p class="lede">(.*?)</p>', body, re.S)
        page["desc"] = description(plain(lede.group(1) if lede else body))
        if page["kind"] != "reference":
            total_words += words

    # the outline and the sources stand outside the reading order
    order = [p for p in pages if p["kind"] != "reference"]
    for page in pages:
        i = order.index(page) if page in order else None
        prev_page = order[i - 1] if i else None
        next_page = order[i + 1] if i is not None and i + 1 < len(order) else None
        html = render_page(page, page["body"], prev_page, next_page)
        with open(os.path.join(BOOK_DIR, page["file"]), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(html)

    with open(os.path.join(BOOK_DIR, "index.html"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_cover(pages, total_words))

    with open(DATA_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump([{"file": p["file"], "title": nav_title(p), "kind": p["kind"]} for p in pages],
                  fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # every .html here is generated, so anything not in the book is stale
    kept = {p["file"] for p in pages} | {"index.html"}
    for name in os.listdir(BOOK_DIR):
        if name.endswith(".html") and name not in kept:
            os.remove(os.path.join(BOOK_DIR, name))

    errors, stats = audit(pages)
    n_ch = sum(1 for p in pages if p["kind"] == "chapter")
    n_app = sum(1 for p in pages if p["kind"] == "appendix")
    n_ref = sum(1 for p in pages if p["kind"] == "reference")
    print(f"pages written: {len(pages)} ({n_ch} chapters, {n_app} appendices, {n_ref} reference) + index.html")
    print(f"figures:       {stats.get('figures', 0)} referenced")
    print(f"words:         {total_words:,} (~{reading_time(minutes(total_words))})")
    for w in warnings:
        print("  warning:", w)
    if errors:
        print("AUDIT ERRORS:")
        for e in errors:
            print("  ", e)
        return 1
    print("link audit:    clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
