#!/usr/bin/env python3
"""Build the web edition of THE SPELLBOOK OF AZEROTH for infuscy.github.io.

Source: azeroth/the-spellbook-of-azeroth.md, the book's Markdown export from Claude Docs
(kept in the repo, excluded from the site by _config.yml). Each `##` section becomes
one reader page in azeroth/:

    how-to-read.html        "How to read this book"
    before-you-cast.html    "Before you cast"
    foundation.html         "The Foundation: the great forces" (with the wheel of forces)
    arcane.html …           "Chapter I — The Arcane" … "Chapter IX — The Dragonflights"
    borrowed-names.html     "Appendix A — Borrowed names"
    sources.html            "Appendix B — Sources"

plus azeroth/index.html (cover and contents, with Jekyll front matter so the book is in
feed.xml and the sitemap) and _data/azeroth_pages.json (the page list the sitemap reads).

The text is never rewritten, only marked up for reading:
  * "### 9. Name"                 -> the spell head: its number in a square spell slot
  * "**Source:** … · **Seal:** …" -> the provenance label; Gold, Silver and Bronze get a
    gauge of three gems (3, 2, 1 filled: the metal colours alone fail a colour-blind check)
  * "**You need:**"               -> the reagent pouch
  * "**Casting**" + its list      -> the casting head and steps numbered on keycaps
  * "**Promised effect:**"        -> set apart, ruled in the chapter's force colour
  * "**Caution:**", and "Plain rules for the roots" with its list -> warning callouts
  * "**Root:**" + "**Kinship:**"  -> the root slip: the old world's half of the spell, on
    its own paper, with an Echo or Borrowed stamp
  * "**Note:**"                   -> a note
  * a bold paragraph on its own in the front and back matter -> a section head
  * "[embedded content: …]"       -> the wheel of the six forces, drawn from FORCES: the
    data of the drawing in the book's Claude Doc (the export keeps only its caption);
    each chapter opens with the wheel, its own force lit
  * "Spell 9", "Chapter III", "Chapters VII and VIII", "Appendix A", "Before you cast",
    Appendix B's spell numbers and the Old Stillness cross-reference -> links
  * italic terms in another language -> lang tags (TERM_LANG)
  * tables                        -> data-label cells that stack on phones

Every page sits in a force: <body data-force="arcane"> etc. (FORCE_OF), which sets the
accent of its ornaments, its cast bar and its spell slots. The pages share
azeroth/book.css (hand-written: this script never touches it), the fonts of The Old
Book of the East (/old-east/fonts/: its Gentium subset has every letter this book uses,
which the build checks) and /js/reader-font.js (the A-/A+ buttons). CSP is
script-src 'self' and style-src 'self': the pages carry no inline scripts or styles.

Usage:
    py scripts/build_azeroth.py [--src path/to/book.md]

Requires Python 3 + the `markdown` package (pip install markdown).
"""
import argparse
import datetime
import html as htmlmod
import json
import math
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
BOOK_DIR = os.path.join(SITE_ROOT, "azeroth")
DEFAULT_SRC = os.path.join(BOOK_DIR, "the-spellbook-of-azeroth.md")
DATA_JSON = os.path.join(SITE_ROOT, "_data", "azeroth_pages.json")
# The type is The Old Book of the East's (scripts/subset_old_east_fonts.py), as for
# The Spellbook of Old Stillness: its Gentium subset already has every letter here
# (ð þ đ š ā ī ū Œ …). check_font_coverage() confirms it on every build.
FONT_DIR = os.path.join(SITE_ROOT, "old-east", "fonts")
FONT_URL = "/old-east/fonts/"

SITE_URL = "https://infuscy.github.io"
BASE = "/azeroth/"
SHORT = "The Spellbook of Azeroth"
AUTHOR = "Buse Florin-Emilian"
WORDS_PER_MINUTE = 230

FRONT = {
    "How to read this book": "how-to-read",
    "Before you cast": "before-you-cast",
    "The Foundation: the great forces": "foundation",
}
# Each chapter's page and force. "key" picks the accent in book.css ([data-force]).
CHAPTERS = {
    "I": ("arcane", "arcane", "the force of Order"),
    "II": ("fel", "fel", "the force of Disorder"),
    "III": ("light", "light", "the Light"),
    "IV": ("void", "void", "the Void"),
    "V": ("life", "life", "the force of Life"),
    "VI": ("death", "death", "the force of Death"),
    "VII": ("elements", "elements", "the four elements"),
    "VIII": ("spirit", "spirit", "spirit, the fifth element"),
    "IX": ("dragons", "dragonflights", "the five dragonflights"),
}
METALS = {"Gold": 3, "Silver": 2, "Bronze": 1}
METAL_RE = re.compile(r"\b(Gold|Silver|Bronze)\b")
KINSHIPS = ("Echo", "Borrowed")

# Italic terms and titles in another language get a lang tag (read aloud in that
# language, never hyphenated as English). Exact matches of an <em>'s text.
TERM_LANG = {
    # Latin
    "Ars Notoria": "la", "notae": "la", "Summa Theologiae": "la", "De praestigiis daemonum": "la",
    "Pseudomonarchia daemonum": "la", "Goetia": "la", "De luce": "la", "lorica": "la",
    "Liber Hymnorum": "la", "Visum et Repertum": "la", "familia Herlechini": "la",
    "tempestarii": "la", "qui malum carmen incantassit": "la", "druides": "la",
    "Codex Regius": "la", "Tabellae Sulis": "la", "Sanhedrin": "arc", "succubus": "la",
    "Liber de nymphis": "la", "Malleus Maleficarum": "la",
    # Greek
    "moly": "grc", "gryps": "grc",
    # Old Norse, Old High German, Old English, Irish
    "níðstöng": "non", "hamr": "non", "úlfheðnar": "non", "berserkr": "non", "Berserkr": "non",
    "rún": "non", "valkyrja": "non", "Gylfaginning": "non", "Sigrdrífumál": "non",
    "Egils saga": "non", "Ynglinga saga": "non", "Hrólfs saga kraka": "non",
    "ben zi bena, bluot zi bluoda, lid zi geliden, sose gelimida sin": "goh",
    "impa": "ang", "līc": "ang", "bean sí": "ga", "Faeth Fiada": "sga",
    # other languages
    "Historia von D. Johann Fausten": "de", "Kobold": "de", "Althochdeutsches Lesebuch": "de",
    "Mélusine": "fr", "Œuvres": "fr", "L'Ars notoria au Moyen Âge": "fr", "ippogrifo": "it",
    "Fukanzazengi": "ja-Latn", "chan": "zh-Latn", "dhyāna": "sa-Latn", "nāga": "sa-Latn",
    "Mahābhārata": "sa-Latn", "ghūl": "ar-Latn", "šaman": "evn", "lwa": "ht", "loa": "fr",
    "doodem": "oj", "golem": "he-Latn",
}

# The book's Old Stillness cross-reference: "Spell 8 of The Spellbook of Old Stillness"
OLD_STILLNESS = "/old-stillness/"
OLD_STILLNESS_SPELLS = {"8": "japan.html"}

# Voluntary AI transparency note (EU AI Act art. 50; see CLAUDE.md, Compliance):
# in every page's footer, and on the cover with the article reference.
TRANSPARENCY = (
    "<strong>Transparency:</strong> this book was compiled with the help of an AI system "
    "(Claude), working from the games, the published lore and the texts listed in "
    "<a href=\"/azeroth/sources.html\">Appendix B</a>; the author reviewed the text against "
    "those sources before publication. Editorial responsibility: "
    f"{AUTHOR} (<a href=\"/#contact\">contact</a>)."
)
TRANSPARENCY_COVER = (TRANSPARENCY + " A transparency statement under Article 50 of "
                      "Regulation (EU) 2024/1689 (the AI Act).")
# A fan work: the same disclaimer as the novel's (novel/index.html).
FAN_NOTE = ("Unofficial, non-commercial fan work. Warcraft is a trademark of Blizzard "
            "Entertainment; this book is not affiliated with or endorsed by Blizzard, uses none "
            "of its art, and will be withdrawn at the request of the rights holder.")

# The cover's epigraph: Egill's warning, from Spell 31 (its words as the book gives them).
EPIGRAPH = ('<figure class="epigraph"><blockquote><p>“No man should carve runes unless he can '
            'read them well.”</p></blockquote><figcaption>Egill Skallagrímsson, in '
            '<em lang="non">Egils saga</em> (c. 1240) · <a href="death.html#spell-31">Spell 31</a>'
            '</figcaption></figure>')

# The share image (img/social-card-azeroth.png) is made by scripts/make_azeroth_card.py.
IMAGE_ALT = ("The Spellbook of Azeroth: the title in gilt on a dark binding, over a wheel of "
             "six coloured gems around the four elements")

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "font-src 'self'; base-uri 'self'; form-action 'none'; object-src 'none'; connect-src 'self'")

ICON_WARN = ('<svg class="caution-icon" viewBox="0 0 24 24" aria-hidden="true" fill="none" '
             'stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round">'
             '<path d="M12 3.5L21.5 20h-19z"/><path d="M12 10v4.5"/><path d="M12 17.3v.2"/></svg>')
# a reagent pouch, tied at the neck
ICON_POUCH = ('<svg class="need-icon" viewBox="0 0 24 24" aria-hidden="true" fill="none" '
              'stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round">'
              '<path d="M9 6.5h6"/><path d="M9.6 6.5L8 3.8h8l-1.6 2.7"/>'
              '<path d="M9 6.5C5.6 9 4.5 12.3 5.2 15.6 6 19.2 8.8 20.5 12 20.5s6-1.3 6.8-4.9'
              'C19.5 12.3 18.4 9 15 6.5"/><path d="M9.5 13.5h5"/></svg>')

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}

# ----------------------------------------------------------------- the wheel of forces
# "At a glance" on the Foundation page is a drawing in the book's Claude Doc that the
# Markdown export replaces with its caption. Its data, as drawn there: the six forces in
# opposed pairs around the elements, each with who wields it and its chapter, set
# clockwise from the top so that every force faces its opposite across the circle.
FORCES = [
    # key, name, wielders, chapter
    ("light", "The Light", "priests, paladins", "III"),
    ("life", "Life", "druids, hunters", "V"),
    ("fel", "Disorder: Fel", "warlocks, demon hunters", "II"),
    ("void", "Shadow and the Void", "shadow priests", "IV"),
    ("death", "Death", "death knights", "VI"),
    ("arcane", "Order: the Arcane", "mages", "I"),
]
OPPOSITE = {"light": "void", "void": "light", "life": "death", "death": "life",
            "fel": "arcane", "arcane": "fel"}
WHEEL_CENTRE = ("The elements", "fire · water", "earth · air", "bound by spirit", "VII", "VIII")
WHEEL_TITLE = "Six forces in three opposed pairs, with the elements at the heart"
WHEEL_SUB = ("Each force sits across the circle from its opposite; the dragonflights "
             "(Chapter IX) carry gifts from several at once")


def roman_to_int(s):
    total = 0
    for i, ch in enumerate(s):
        v = ROMAN[ch]
        total += -v if i + 1 < len(s) and ROMAN[s[i + 1]] > v else v
    return total


def strip_tags(s):
    return re.sub(r"<[^>]+>", "", s)


def plain(s):
    """Tag-free, entity-free text."""
    return htmlmod.unescape(strip_tags(s))


def attr(s):
    return htmlmod.escape(s, quote=True)


def slugify(s):
    s = plain(s).replace("’", "").replace("'", "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def word_count(s):
    return len(re.findall(r"\S+", plain(s)))


def minutes(words):
    return max(1, round(words / WORDS_PER_MINUTE))


def num(x):
    """SVG coordinates: one decimal, no trailing zero."""
    return f"{x:.1f}".rstrip("0").rstrip(".")


# ----------------------------------------------------------------- source

BYLINE = re.compile(r"^([A-Z][a-z]{2}) (\d{1,2}), (\d{4}) · @\S+$")
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def parse_book(text):
    """-> title, date of the byline, the intro paragraphs (Markdown), [{heading, md}]."""
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    m = re.match(r"# (.+)", lines[0])
    if not m:
        raise SystemExit("ERROR: the source must start with '# <title>'")
    title = m.group(1).strip()
    first_h2 = next(i for i, ln in enumerate(lines) if ln.startswith("## "))
    date, intro = None, []
    for ln in (ln.strip() for ln in lines[1:first_h2]):
        bm = BYLINE.match(ln)
        if bm and date is None:
            date = datetime.date(int(bm.group(3)), MONTHS[bm.group(1)], int(bm.group(2)))
        elif ln:
            intro.append(ln)
    if date is None:
        raise SystemExit("ERROR: no 'Mon D, YYYY · @name' byline under the title")
    sections, cur = [], None
    for ln in lines[first_h2:]:
        if ln.startswith("## "):
            cur = {"heading": ln[3:].strip(), "md": []}
            sections.append(cur)
        else:
            cur["md"].append(ln)
    for s in sections:
        s["md"] = "\n".join(s["md"]).strip() + "\n"
    return title, date, intro, sections


SMARTY_ENTITIES = {"&ldquo;": "“", "&rdquo;": "”", "&lsquo;": "‘",
                   "&rsquo;": "’", "&hellip;": "…", "&ndash;": "–",
                   "&mdash;": "—", "&laquo;": "«", "&raquo;": "»"}


def md_to_html(src):
    # The export indents sub-items by three spaces; Python-Markdown nests them at four.
    src = re.sub(r"^ {3}(?=[-*] |\d+\. )", "    ", src, flags=re.M)
    md = markdown.Markdown(extensions=["tables", "sane_lists", "smarty"])
    out = md.convert(src)
    for ent, ch in SMARTY_ENTITIES.items():
        out = out.replace(ent, ch)
    if re.search(r"<li>\s*<p>", out):
        raise SystemExit("ERROR: a loose list (blank lines between items) slipped in; "
                         "the block splitter expects tight lists")
    return out


def md_inline(s):
    """A heading's Markdown -> inline HTML (curly quotes, italics)."""
    out = md_to_html(s).strip()
    return re.sub(r"^<p>(.*)</p>$", r"\1", out, flags=re.S)


def tag_terms(html):
    """<em>term</em> -> <em lang="…">term</em> for the terms in TERM_LANG."""
    def sub(m):
        text = plain(m.group(1)).replace("’", "'")
        lang = TERM_LANG.get(text)
        return f'<em lang="{lang}">{m.group(1)}</em>' if lang else m.group(0)
    return re.sub(r"<em>((?:(?!</?em>).)+)</em>", sub, html)


def split_title(s):
    """'Name — gloss' or 'Name: gloss' -> (name, separator, gloss)."""
    m = re.match(r"^(.*?)( — |: )(.+)$", s)
    return (m.group(1), m.group(2), m.group(3)) if m else (s, "", "")


def page_meta(heading):
    m = re.match(r"Chapter ([IVX]+) — (.+)$", heading)
    if m:
        name, numeral = m.group(2), m.group(1)
        if numeral not in CHAPTERS:
            raise SystemExit(f"ERROR: chapter {numeral} has no force in CHAPTERS")
        key, file, force = CHAPTERS[numeral]
        return {"kind": "chapter", "num": numeral, "n": roman_to_int(numeral),
                "name": md_inline(name), "plain_name": name, "kicker": f"Chapter {numeral}",
                "file": file + ".html", "force": key, "force_name": force}
    m = re.match(r"Appendix ([A-Z]) — (.+)$", heading)
    if m:
        name = m.group(2)
        return {"kind": "back", "num": m.group(1), "n": m.group(1), "name": md_inline(name),
                "plain_name": name, "kicker": f"Appendix {m.group(1)}",
                "file": slugify(re.sub(r"^The ", "", name)) + ".html", "force": "book"}
    if heading in FRONT:
        return {"kind": "front", "num": "", "n": "", "name": md_inline(heading), "plain_name": heading,
                "kicker": "", "file": FRONT[heading] + ".html", "force": "book"}
    raise SystemExit(f"ERROR: unknown section heading {heading!r} (add it to FRONT)")


# ----------------------------------------------------------------- blocks

def split_blocks(html):
    """Top-level blocks of Python-Markdown output, as [tag, html] pairs."""
    blocks, pos, n = [], 0, len(html)
    while True:
        pos = re.compile(r"\s*").match(html, pos).end()
        if pos >= n:
            return blocks
        m = re.compile(r"<(\w+)").match(html, pos)
        if not m:
            raise SystemExit(f"ERROR: stray text in Markdown output: {html[pos:pos + 80]!r}")
        tag = m.group(1).lower()
        if tag in ("hr", "br", "img"):
            end = html.index(">", pos) + 1
        else:
            depth, end = 0, None
            for t in re.compile(rf"<(/?){tag}\b[^>]*>").finditer(html, pos):
                depth += -1 if t.group(1) else 1
                if depth == 0:
                    end = t.end()
                    break
            if end is None:
                raise SystemExit(f"ERROR: unclosed <{tag}> in Markdown output")
        blocks.append([tag, html[pos:end]])
        pos = end


def p_inner(block):
    return re.match(r"<p>(.*)</p>$", block, re.S).group(1)


LEAD_STRONG = re.compile(r"^<strong>(.*?)</strong>(.*)$", re.S)
BOLD_ONLY = re.compile(r"<strong>((?:(?!</?strong>).)+)</strong>", re.S)
EMBED = re.compile(r"(?:&#91;|\[)embedded content: (.+?)\\?\]", re.S)
SOURCE_SEAL = re.compile(r"^<strong>Source:</strong>\s*(.*?)\s*·\s*<strong>Seal:</strong>\s*(.*)$", re.S)


def lead(block):
    """(label, rest) when a paragraph opens with a bold label, else (None, None)."""
    m = LEAD_STRONG.match(p_inner(block))
    return (m.group(1), m.group(2)) if m else (None, None)


def gauge(metal):
    depth = METALS[metal]
    marks = "".join('<i class="on"></i>' if k < depth else "<i></i>" for k in range(3))
    return f'<span class="gauge" aria-hidden="true">{marks}</span>'


def seal_html(text):
    """Every metal in a seal gets its gauge of gems."""
    return METAL_RE.sub(lambda m: f'<span class="metal metal-{m.group(1).lower()}">'
                                  f'{gauge(m.group(1))}{m.group(1)}</span>', text)


def seal_mark(metal):
    """The gauge alone, for the contents lists (the name of the metal is read aloud)."""
    if not metal:
        return ""
    return (f'<span class="toc-seal metal-{metal.lower()}">{gauge(metal)}'
            f'<span class="vh">, seal: {metal}</span></span>')


def stamp(kin):
    return f'<span class="kin-stamp kin-{kin.lower()}">{kin}</span>'


def render_list(block, ordered_cls=None):
    """A list whose items open in bold: a label ("Source:") is a small-capital rubric,
    a sentence ("The Arcane draws the Legion.") a bold lead."""
    def lead_tag(m):
        text = plain(m.group(1)).strip()
        cls = "rubric" if text.endswith(":") else "li-lead"
        return f'<li><strong class="{cls}">{m.group(1)}</strong>'
    block = re.sub(r"<li><strong>((?:(?!</?strong>).)*)</strong>", lead_tag, block, flags=re.S)
    if ordered_cls and block.startswith("<ol>"):
        block = f'<ol class="{ordered_cls}">' + block[len("<ol>"):]
    return block


def render_steps(block):
    block = block.replace("<li><strong>", '<li><strong class="step-lead">')
    return '<ol class="steps">' + block[len("<ol>"):] if block.startswith("<ol>") else block


def render_table(block):
    heads = [plain(h).strip() for h in re.findall(r"<th[^>]*>(.*?)</th>", block, re.S)]
    kind = {"Seal": "seals", "Kinship": "kinships", "Word": "borrowed",
            "Spells": "shelf", "Force": "forces"}.get(heads[0] if heads else None, "")

    def row(m):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", m.group(1), re.S)
        out = []
        for k, c in enumerate(cells):
            label = heads[k] if k < len(heads) else ""
            if kind == "seals" and k == 0:
                c = seal_html(c)
            elif kind == "kinships" and k == 0 and plain(c).strip() in KINSHIPS:
                c = stamp(plain(c).strip())
            out.append(f'<td role="cell" data-label="{attr(label)}">{c}</td>')
        return '<tr role="row">' + "".join(out) + "</tr>"

    block = re.sub(r"<tr>\s*(<td.*?)</tr>", row, block, flags=re.S)
    block = (block.replace("<table>", f'<table role="table"{f" class={chr(34)}{kind}{chr(34)}" if kind else ""}>')
             .replace("<thead>", '<thead role="rowgroup">')
             .replace("<tbody>", '<tbody role="rowgroup">')
             .replace("<th>", '<th role="columnheader">')
             .replace("<tr>", '<tr role="row">'))
    # the borrowed names widen past the text column on large screens
    wide = " table-wide" if kind in ("borrowed",) else ""
    return f'<div class="table-wrap{wide}">{block}</div>'


# ----------------------------------------------------------------- the wheel, drawn

def gem_points(cx, cy, r, angle, size):
    """A gem (a long rhombus) at angle `angle` on a circle, pointing outward."""
    a = math.radians(angle)
    ux, uy = math.cos(a), math.sin(a)        # outward
    vx, vy = -uy, ux                          # across
    x, y = cx + r * ux, cy + r * uy
    out_ = (x + ux * size * 1.25, y + uy * size * 1.25)
    in_ = (x - ux * size * 1.25, y - uy * size * 1.25)
    left = (x + vx * size * .72, y + vy * size * .72)
    right = (x - vx * size * .72, y - vy * size * .72)
    return " ".join(f"{num(px)},{num(py)}" for px, py in (out_, left, in_, right))


def wheel(cls, lit=None, variant="orn"):
    """The book's emblem: six gems, one per force, on a ring, each facing its opposite
    across the circle (the lines between them), around the elements' circle and its
    four-pointed star. `lit` lights one force (a chapter head): the other gems dim; the
    elements, spirit and the dragonflights light the centre, the star or the ring.
    "mark" is the top-bar size: one colour, heavier lines."""
    if variant == "mark":
        dots = "".join(
            f'<circle class="wm-dot" cx="{num(24 + 17 * math.cos(math.radians(a)))}" '
            f'cy="{num(24 + 17 * math.sin(math.radians(a)))}" r="3"/>'
            for a in (-90, -30, 30, 90, 150, 210))
        return (f'<svg class="{cls}" viewBox="0 0 48 48" aria-hidden="true" focusable="false">'
                '<circle class="wm-ring" cx="24" cy="24" r="17" stroke-width="2.2"/>'
                f'{dots}<path class="wm-star" d="M24 15.5L26.2 21.8 32.5 24 26.2 26.2 24 32.5 '
                '21.8 26.2 15.5 24 21.8 21.8Z"/></svg>')
    cx = cy = 60
    R = 41
    angles = {"light": -90, "life": -30, "fel": 30, "void": 90, "death": 150, "arcane": 210}
    lines = "".join(
        f'<path class="wh-axis" d="M{num(cx + R * math.cos(math.radians(a)))} '
        f'{num(cy + R * math.sin(math.radians(a)))}L{num(cx - R * math.cos(math.radians(a)))} '
        f'{num(cy - R * math.sin(math.radians(a)))}"/>'
        for a in (-90, -30, 30))
    gems = "".join(
        f'<polygon class="wh-gem wh-{k}{" is-lit" if lit == k else ""}" '
        f'points="{gem_points(cx, cy, R, a, 8)}"/>'
        for k, a in angles.items())
    centre_lit = " is-lit" if lit == "elements" else ""
    star_lit = " is-lit" if lit == "spirit" else ""
    ring_lit = " is-lit" if lit == "dragons" else ""
    halo = ('<circle class="wh-halo" cx="60" cy="60" r="56"/>' if variant == "cover" else "")
    dim = " has-lit" if lit else ""
    return (f'<svg class="{cls}{dim}" viewBox="0 0 120 120" aria-hidden="true" focusable="false">{halo}'
            f'<circle class="wh-ring{ring_lit}" cx="60" cy="60" r="{R}"/>{lines}'
            f'<circle class="wh-core{centre_lit}" cx="60" cy="60" r="17"/>'
            f'<path class="wh-star{star_lit}" d="M60 47.5L62.9 57.1 72.5 60 62.9 62.9 60 72.5 '
            f'57.1 62.9 47.5 60 57.1 57.1Z"/>{gems}</svg>')


def wheel_svg(layout, chapter_files):
    """The Foundation's drawing as inline SVG: on wide screens the six forces around the
    circle of the elements, every force across from its opposite; on phones the three pairs
    in rows. Each force links to its chapter. Colours are book.css's."""
    if layout == "wide":
        W, H = 640, 452
        bw, bh, ccx, ccy, cr = 200, 54, 320, 226, 82
        pos = {"light": (320, 52), "life": (530, 142), "fel": (530, 310),
               "void": (320, 400), "death": (110, 310), "arcane": (110, 142)}
    else:
        W, H = 340, 330
        bw, bh, ccx, ccy, cr = 150, 54, 170, 274, 0
        pos = {"light": (85, 30), "void": (255, 30), "arcane": (85, 102), "fel": (255, 102),
               "life": (85, 174), "death": (255, 174)}
    out = [f'<svg class="wheel-svg wheel-{layout}" viewBox="0 0 {W} {H}" role="img" '
           f'aria-labelledby="wheel-title wheel-sub">']
    if layout == "wide":
        # dashed spokes from each force to the circle of the elements
        for k, (x, y) in pos.items():
            dx, dy = x - ccx, y - ccy
            d = math.hypot(dx, dy)
            ux, uy = dx / d, dy / d
            # leave the box at its edge, reach the circle at its rim
            t = min((bw / 2) / abs(ux) if ux else 1e9, (bh / 2) / abs(uy) if uy else 1e9)
            x0, y0 = x - ux * t, y - uy * t
            x1, y1 = ccx + ux * cr, ccy + uy * cr
            out.append(f'<path class="w-spoke" d="M{num(x0)} {num(y0)}L{num(x1)} {num(y1)}"/>')
        out.append(f'<circle class="w-core" cx="{ccx}" cy="{ccy}" r="{cr}"/>')
        name, l1, l2, l3, c1, c2 = WHEEL_CENTRE
        out.append(f'<text class="w-name" x="{ccx}" y="{ccy - 28}" text-anchor="middle">{name}</text>'
                   f'<text class="w-sub" x="{ccx}" y="{ccy - 7}" text-anchor="middle">{l1}</text>'
                   f'<text class="w-sub" x="{ccx}" y="{ccy + 10}" text-anchor="middle">{l2}</text>'
                   f'<text class="w-quiet" x="{ccx}" y="{ccy + 30}" text-anchor="middle">{l3}</text>'
                   f'<text class="w-quiet" x="{ccx}" y="{ccy + 47}" text-anchor="middle">'
                   f'<a href="{chapter_files.get(c1, "")}">Ch. {c1}</a>–'
                   f'<a href="{chapter_files.get(c2, "")}">{c2}</a></text>')
    else:
        # the three pairs: each row is a force and its opposite, joined by a double arrow
        for y in (30, 102, 174):
            out.append(f'<path class="w-pair" d="M163 {y}H177"/>'
                       f'<path class="w-pair-tip" d="M166 {y - 3.5}L162 {y}L166 {y + 3.5}'
                       f'M174 {y - 3.5}L178 {y}L174 {y + 3.5}"/>')
        name, l1, l2, l3, c1, c2 = WHEEL_CENTRE
        out.append(f'<rect class="w-core" x="10" y="{ccy - 44}" width="320" height="84" rx="12"/>'
                   f'<text class="w-name" x="{ccx}" y="{ccy - 18}" text-anchor="middle">{name}</text>'
                   f'<text class="w-sub" x="{ccx}" y="{ccy + 2}" text-anchor="middle">{l1} · {l2}</text>'
                   f'<text class="w-quiet" x="{ccx}" y="{ccy + 22}" text-anchor="middle">{l3} · '
                   f'<a href="{chapter_files.get(c1, "")}">Ch. {c1}</a>–'
                   f'<a href="{chapter_files.get(c2, "")}">{c2}</a></text>')
    for key, name, who, chap in FORCES:
        x, y = pos[key]
        href = chapter_files.get(chap, "")
        out.append(f'<a href="{href}" class="w-force w-{key}">'
                   f'<rect class="w-box" x="{num(x - bw / 2)}" y="{num(y - bh / 2)}" width="{bw}" '
                   f'height="{bh}" rx="9"/>'
                   f'<text class="w-name" x="{x}" y="{y - 4}" text-anchor="middle">{name}</text>'
                   f'<text class="w-sub" x="{x}" y="{y + 15}" text-anchor="middle">'
                   f'{who if layout == "wide" or len(who) < 20 else who.split(",")[0]} · Ch. {chap}</text></a>')
    out.append("</svg>")
    return "".join(out)


def wheel_figure(caption, chapter_files):
    names = {k: n for k, n, _w, _c in FORCES}
    rows = "".join(
        f'<tr role="row"><td role="cell" data-label="Force"><a href="{chapter_files.get(chap, "")}">'
        f'{name}</a></td><td role="cell" data-label="Its opposite">{names[OPPOSITE[key]]}</td>'
        f'<td role="cell" data-label="Who wields it">{who}</td>'
        f'<td role="cell" data-label="Chapter">{chap}</td></tr>'
        for key, name, who, chap in FORCES)
    rows += ('<tr role="row"><td role="cell" data-label="Force">The elements and spirit</td>'
             '<td role="cell" data-label="Its opposite">none: they hold the centre</td>'
             '<td role="cell" data-label="Who wields it">shamans; mages bend fire and frost</td>'
             '<td role="cell" data-label="Chapter">VII, VIII</td></tr>')
    table = ('<div class="table-wrap"><table role="table" class="forces"><thead role="rowgroup">'
             '<tr role="row"><th role="columnheader">Force</th><th role="columnheader">Its opposite</th>'
             '<th role="columnheader">Who wields it</th><th role="columnheader">Chapter</th>'
             f'</tr></thead><tbody role="rowgroup">{rows}</tbody></table></div>')
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return (f'<figure class="glance" id="at-a-glance"><p class="glance-title" id="wheel-title">{WHEEL_TITLE}</p>'
            f'<p class="glance-sub" id="wheel-sub">{WHEEL_SUB}</p>'
            f'{wheel_svg("wide", chapter_files)}{wheel_svg("narrow", chapter_files)}{cap}'
            f'<details class="glance-data"><summary>The forces as a table</summary>{table}</details>'
            f'</figure>')


# ----------------------------------------------------------------- spells

def casting_head(rest):
    note = rest.strip()
    note_html = f'<span class="casting-note"> {note}</span>' if note else ""
    return f'<h3 class="casting-head">Casting{note_html}</h3>'


def provenance(source, seal):
    rows = [f'<p class="prov-row"><span class="prov-cap">Source<span class="vh">:</span></span>'
            f'<span class="prov-text">{source}</span></p>']
    if seal:
        rows.append(f'<p class="prov-row prov-seal"><span class="prov-cap">Seal<span class="vh">:</span>'
                    f'</span><span class="prov-text">{seal_html(seal)}</span></p>')
    return f'<div class="provenance">{"".join(rows)}</div>'


def caution_block(label, rest):
    return (f'<div class="caution" role="note">{ICON_WARN}<p><strong class="caution-cap">{label}</strong>'
            f'{rest}</p></div>')


def need_block(rest):
    return (f'<div class="need">{ICON_POUCH}<p><span class="need-cap">You need<span class="vh">:</span>'
            f'</span> {rest.strip()}</p></div>')


def root_slip(root_rest, kin_rest, where):
    """The root and its kinship, as one slip from the old world's archive."""
    kin_html = ""
    if kin_rest is not None:
        m = re.match(r"\s*(Echo|Borrowed)\b\.?\s*(.*)$", kin_rest, re.S)
        if m:
            more = m.group(2).strip()
            kin_html = (f'<p class="kinship"><span class="kin-cap">Kinship<span class="vh">:</span></span>'
                        f'{stamp(m.group(1))}{(" " + more) if more else ""}</p>')
        else:
            print(f"  {where}: a Kinship that is neither Echo nor Borrowed")
            kin_html = f'<p class="kinship"><span class="kin-cap">Kinship</span> {kin_rest}</p>'
    else:
        print(f"  {where}: a Root without a Kinship")
    return (f'<div class="root"><p class="root-text"><span class="root-cap">Root<span class="vh">:</span>'
            f'</span> {root_rest.strip()}</p>{kin_html}</div>')


def transform_spell(blocks, where):
    """A spell's blocks -> (html, the first metal of its seal)."""
    out, metal, i, n = [], None, 0, len(blocks)
    while i < n:
        tag, b = blocks[i]
        if tag == "p":
            inner = p_inner(b)
            m = SOURCE_SEAL.match(inner)
            if m:
                out.append(provenance(m.group(1), m.group(2)))
                mm = METAL_RE.search(plain(m.group(2)))
                metal = metal or (mm.group(1) if mm else None)
                i += 1
                continue
            label, rest = lead(b)
            if label is not None:
                key = plain(label).strip().rstrip(":")
                if key == "Casting":
                    out.append(casting_head(rest))
                elif key == "You need":
                    out.append(need_block(rest))
                elif key == "Promised effect":
                    out.append(f'<div class="effect"><p><strong class="effect-cap">{label}</strong>{rest}</p></div>')
                elif key == "Caution":
                    out.append(caution_block(label, rest))
                elif key == "Root":
                    kin = None
                    if i + 1 < n and blocks[i + 1][0] == "p":
                        klabel, krest = lead(blocks[i + 1][1])
                        if klabel is not None and plain(klabel).strip().rstrip(":") == "Kinship":
                            kin = krest
                            i += 1
                    out.append(root_slip(rest, kin, where))
                elif key == "Kinship":
                    print(f"  {where}: a Kinship without a Root")
                    out.append(f'<p class="kinship">{rest}</p>')
                elif key == "Note":
                    out.append(f'<p class="note"><strong class="note-cap">{label}</strong>{rest}</p>')
                elif key == "Source":
                    print(f"  {where}: a Source without a Seal")
                    out.append(provenance(rest.strip(), None))
                else:
                    print(f"  {where}: unknown label {key!r} (kept as a rubric)")
                    out.append(f'<p><strong class="rubric">{label}</strong>{rest}</p>')
                i += 1
                continue
            out.append(b)
        elif tag == "ol":
            out.append(render_steps(b))
        elif tag == "ul":
            out.append(render_list(b))
        elif tag == "table":
            out.append(render_table(b))
        else:
            out.append(b)
        i += 1
    return "\n".join(out), metal


def spell_heading(h3):
    """'9. Metamorphosis' -> id, number, name."""
    m = re.match(r"^(\d+)\.\s+(.+)$", h3, re.S)
    if m:
        return {"id": f"spell-{m.group(1)}", "num": m.group(1), "name": m.group(2).strip()}
    return {"id": slugify(h3), "num": "", "name": h3.strip()}


def spell_h2(s):
    parts = []
    if s["num"]:
        parts.append(f'<span class="sp-num"><span class="vh">Spell </span><span class="sp-slot">{s["num"]}'
                     f'</span><span class="vh">: </span></span>')
    parts.append(f'<span class="sp-name">{s["name"]}</span>')
    return "".join(parts)


def toc_item(href, s):
    lead_mark = f'<span class="toc-n">{s["num"]}</span>' if s["num"] else '<span class="toc-n"></span>'
    return (f'<li><a href="{href}">{lead_mark}<span class="toc-name">{s["name"]}</span>'
            f'{seal_mark(s.get("metal"))}</a></li>')


# ----------------------------------------------------------------- front and back matter

def transform_matter(blocks, chapter_files):
    """Bold paragraphs on their own become section heads; the embed becomes the wheel.
    -> (html, [(id, heading html)])"""
    out, heads, i, n = [], [], 0, len(blocks)
    while i < n:
        tag, b = blocks[i]
        if tag == "p":
            inner = p_inner(b)
            bm = BOLD_ONLY.fullmatch(inner.strip())
            if bm:
                text = bm.group(1)
                sid = slugify(text)
                heads.append((sid, text))
                nxt = blocks[i + 1] if i + 1 < n else None
                if plain(text).startswith("Plain rules") and nxt and nxt[0] in ("ul", "ol"):
                    out.append(f'<section class="caution caution-rules" aria-labelledby="{sid}">{ICON_WARN}'
                               f'<div><h2 class="caution-head" id="{sid}">{text}</h2>{render_list(nxt[1])}'
                               f'</div></section>')
                    i += 2
                    continue
                out.append(f'<h2 class="sub-head" id="{sid}">{text}</h2>')
                i += 1
                continue
            em = EMBED.fullmatch(inner.strip())
            if em:
                # the paragraph right after an embed is its caption
                cap = None
                if i + 1 < n and blocks[i + 1][0] == "p" and not lead(blocks[i + 1][1])[0]:
                    cap = p_inner(blocks[i + 1][1])
                    i += 1
                out.append(wheel_figure(cap, chapter_files))
                i += 1
                continue
            if plain(inner).startswith("This is an unofficial"):
                out.append(b.replace("<p>", '<p class="fan-note">', 1))
                i += 1
                continue
            out.append(b)
        elif tag in ("ul", "ol"):
            out.append(render_list(b))
        elif tag == "table":
            out.append(render_table(b))
        else:
            out.append(b)
        i += 1
    return "\n".join(out), heads


def build_body(html, meta, chapter_files):
    """Section HTML -> (lede text, body html, toc entries, section heads)."""
    blocks = split_blocks(html)
    intro, sections, cur = [], [], None
    for tag, b in blocks:
        if tag == "h3":
            cur = {"title": re.match(r"<h3>(.*)</h3>$", b, re.S).group(1), "blocks": []}
            sections.append(cur)
        elif cur is None:
            intro.append([tag, b])
        else:
            cur["blocks"].append([tag, b])

    parts, lede_text, heads = [], "", []
    if intro and intro[0][0] == "p" and not lead(intro[0][1])[0]:
        lede_text = plain(p_inner(intro[0][1]))
        parts.append(intro[0][1].replace("<p>", '<p class="lede">', 1))
        intro = intro[1:]
    if intro:
        body, heads = transform_matter(intro, chapter_files)
        if len(heads) > 1:
            items = "".join(f'<li><a href="#{sid}">{text}</a></li>' for sid, text in heads)
            parts.append(f'<nav class="in-book in-page" aria-label="On this page">'
                         f'<p class="in-book-cap">On this page</p><ol>{items}</ol></nav>')
        parts.append(body)

    toc, seen, rendered = [], set(), []
    for s in sections:
        s.update(spell_heading(s["title"]))
        while s["id"] in seen:
            s["id"] += "-2"
        seen.add(s["id"])
        body, s["metal"] = transform_spell(s["blocks"], f'{meta["file"]} {plain(s["name"])}')
        rendered.append((s, body))
        toc.append({k: s[k] for k in ("id", "num", "name", "metal")})
    if len(toc) > 1:
        items = "".join(toc_item(f'#{t["id"]}', t) for t in toc)
        parts.append(f'<nav class="in-book" aria-label="In this chapter"><p class="in-book-cap">'
                     f'In this chapter</p><ol>{items}</ol></nav>')
    for s, body in rendered:
        parts.append(f'<section class="spell" aria-labelledby="{s["id"]}">'
                     f'<h2 id="{s["id"]}">{spell_h2(s)}</h2>\n{body}\n</section>')
    return lede_text, "\n".join(parts), toc, heads


# ----------------------------------------------------------------- inline pass

SPELLS_RE = re.compile(r"\bSpells? \d+(?:(?:, | and | or |–)\d+)*\b")
CHAPTERS_RE = re.compile(r"\bChapters? ([IVX]+)(?: and ([IVX]+))?\b")
APPENDIX_RE = re.compile(r"\bAppendix ([A-Z])\b")
BEFORE_RE = re.compile(r"\bBefore you cast\b")
OS_SPELL_RE = re.compile(r"Spell (\d+) of <em>The Spellbook of Old Stillness</em>")
OS_BOOK_RE = re.compile(r"<em>The Spellbook of Old Stillness</em>")


def inline_pass(html, current, files):
    """Cross-references become links. Text inside links, headings, the navigation and
    the wheel's SVG is left alone; a reference to the page itself stays text."""
    spell_files, chapter_files, appendix_files = files["spells"], files["chapters"], files["appendices"]

    def href(target, frag=""):
        if not target:
            return None
        if target == current:
            return f"#{frag}" if frag else None
        return f"{target}#{frag}" if frag else target

    def link(text, h, name=None):
        if not h:
            return text
        label = f' aria-label="{name}"' if name else ""
        return f'<a class="xref" href="{h}"{label}>{text}</a>'

    def spell_link(n, text=None):
        """A bare number ("Spells 9 and 10", "3, 20") is read aloud as "Spell 9"."""
        h = href(spell_files.get(n), f"spell-{n}") if n in spell_files else None
        return link(text or n, h, None if text else f"Spell {n}")

    def spells_ref(m):
        nums = re.findall(r"\d+", m.group(0))
        if len(nums) == 1:
            return spell_link(nums[0], m.group(0))
        return re.sub(r"\d+", lambda mm: spell_link(mm.group(0)), m.group(0))

    def chapters_ref(m):
        out = link(f"Chapter{'s' if m.group(2) else ''} {m.group(1)}", href(chapter_files.get(m.group(1))))
        if m.group(2):
            out += " and " + link(m.group(2), href(chapter_files.get(m.group(2))), f"Chapter {m.group(2)}")
        return out

    # The Spellbook of Old Stillness: its spell, then the book itself
    html = OS_SPELL_RE.sub(
        lambda m: (f'<a class="xref" href="{OLD_STILLNESS}{OLD_STILLNESS_SPELLS[m.group(1)]}#spell-{m.group(1)}">'
                   f'{m.group(0)}</a>') if m.group(1) in OLD_STILLNESS_SPELLS else m.group(0), html)
    # Appendix B: "3, 20" are spell numbers
    html = re.sub(r'(data-label="Spells">)([\d–, ]+)(</td>)',
                  lambda m: m.group(1) + re.sub(r"\d+", lambda mm: spell_link(mm.group(0)), m.group(2))
                  + m.group(3), html)

    out, skip = [], 0
    for tok in re.split(r"(<[^>]+>)", html):
        if tok.startswith("<"):
            m = re.match(r"<(/?)(a|h1|h2|h3|nav|svg|summary)\b", tok)
            if m:
                skip += -1 if m.group(1) else 1
            out.append(tok)
            continue
        if not skip:
            tok = SPELLS_RE.sub(spells_ref, tok)
            tok = CHAPTERS_RE.sub(chapters_ref, tok)
            tok = APPENDIX_RE.sub(lambda m: link(m.group(0), href(appendix_files.get(m.group(1)))), tok)
            tok = BEFORE_RE.sub(lambda m: link(m.group(0), href(files["before"])), tok)
        out.append(tok)
    html = "".join(out)
    # the book title alone, where it is not already inside a link
    parts, depth = [], 0
    for tok in re.split(r"(<a\b[^>]*>|</a>)", html):
        if tok.startswith("<a"):
            depth += 1
        elif tok == "</a>":
            depth -= 1
        elif depth == 0:
            tok = OS_BOOK_RE.sub(lambda m: f'<a class="xref" href="{OLD_STILLNESS}">{m.group(0)}</a>', tok)
        parts.append(tok)
    return "".join(parts)


def check_quotes(html, where):
    """Smart quotes facing the wrong way are the usual conversion slip."""
    text = plain(html)
    bad = re.findall(r".{0,20}(?:\s”|“\s|\s’(?![0-9])).{0,20}", text)
    for b in bad:
        print(f"  quote check {where}: …{b}…")


def check_font_coverage(paths):
    """Every character a reader sees must be in the web fonts (Old East's Gentium subset);
    a missing one would be drawn in a fallback font. Warns, does not fail."""
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        print("font coverage: skipped (fontTools not installed)")
        return
    fonts = sorted(f for f in os.listdir(FONT_DIR) if f.endswith(".woff")) if os.path.isdir(FONT_DIR) else []
    if not fonts:
        print(f"font coverage: skipped (no fonts in {FONT_DIR})")
        return
    seen = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            page = fh.read()
        body = page[page.find("<body"):]
        text = plain(body) + "".join(htmlmod.unescape(v) for v in re.findall(r'(?:data-label|aria-label)="([^"]*)"', body))
        for ch in text:
            if not ch.isspace() or ch == " ":
                seen.setdefault(ch, os.path.basename(path))
    missing = []
    for name in fonts:
        cmap = TTFont(os.path.join(FONT_DIR, name)).getBestCmap()
        missing += [(name, ch) for ch in seen if ord(ch) not in cmap]
    if missing:
        print("FONT COVERAGE: characters missing from the web fonts (they fall back to system serifs):")
        for name, ch in missing:
            print(f"   U+{ord(ch):04X} {ch!r} in {name} (first on {seen[ch]})")
    else:
        print(f"font coverage: all {len(seen)} characters in {len(fonts)} fonts")


def description(text, limit=155):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:—-") + "…"
    return text


# ----------------------------------------------------------------- templates

HEAD = """<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{csp}">
<meta name="referrer" content="strict-origin-when-cross-origin">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#f3eee3" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#14130f" media="(prefers-color-scheme: dark)">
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
<meta property="og:image" content="{site}/img/social-card-azeroth.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{image_alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{og_title}">
<meta name="twitter:description" content="{desc}">
<meta name="twitter:image" content="{site}/img/social-card-azeroth.png">
<link rel="preload" href="{fonts}old-east-text-regular.woff" as="font" type="font/woff" crossorigin>
<link rel="preload" href="{fonts}old-east-text-italic.woff" as="font" type="font/woff" crossorigin>
<link rel="stylesheet" href="/azeroth/book.css">"""

TOPBAR = """<a class="skip-link" href="#{target}">Skip to the text</a>
<header class="topbar">
  <a class="topbar-book" href="/azeroth/" aria-label="The Spellbook of Azeroth">{mark}<span><span class="tb-pre">The Spellbook of </span>Azeroth</span></a>
  {controls}
</header>"""

FONT_CONTROLS = ('<span class="font-controls"><button class="font-btn" id="fontDown" type="button" '
                 'title="Smaller text" aria-label="Decrease font size">A−</button>'
                 '<button class="font-btn" id="fontUp" type="button" title="Larger text" '
                 'aria-label="Increase font size">A+</button></span>')

FOOTER = """<footer class="book-foot">
  <p class="foot-note">{transparency}</p>
  <p class="foot-fan">{fan}</p>
  <p class="foot-links"><a href="/azeroth/">Contents</a> · <a href="/">Febuse</a> · <a href="/privacy/">Privacy</a></p>
</footer>"""


def head_html(title, desc, url, og_type):
    return HEAD.format(csp=CSP, title=attr(title), desc=attr(desc), author=AUTHOR, url=url, site=SITE_URL,
                       og_type=og_type, og_title=attr(title), image_alt=attr(IMAGE_ALT), fonts=FONT_URL)


def nav_title(meta):
    if meta["kind"] in ("chapter", "back"):
        return f'{meta["kicker"]} · {plain(meta["name"])}'
    return plain(meta["name"])


def chapter_head(meta):
    kicker = f'<p class="kicker">{meta["kicker"]}</p>' if meta["kicker"] else ""
    name, sep, gloss = split_title(meta["name"])
    h1 = (f'<h1>{name}<span class="vh">{sep}</span><span class="h1-gloss">{gloss}</span></h1>' if gloss
          else f'<h1>{name}</h1>')
    if meta["kind"] == "chapter":
        count = sum(1 for t in meta["toc"] if t["num"])
        tip = f'{plain(meta["name"])}: its place among the forces, on the wheel in the Foundation'
        extra = (f'<p class="chapter-span">{count} spell{"s" if count != 1 else ""} · {meta["force_name"]}</p>'
                 f'<a class="force-mark" href="foundation.html#at-a-glance" aria-label="{attr(tip)}" '
                 f'title="{attr(tip)}">{wheel("force-wheel", meta["force"])}</a>')
    else:
        extra = f'<div class="ornament">{wheel("orn-wheel")}</div>'
    return f'<header class="chapter-head">\n{kicker}{h1}\n{extra}\n</header>'


def render_page(meta, body, prev_meta, next_meta, desc):
    title = f"{nav_title(meta)} — {SHORT}"
    url = f"{SITE_URL}{BASE}{meta['file']}"
    head = head_html(title, desc, url, "article")
    rel = ""
    if prev_meta:
        rel += f'\n<link rel="prev" href="{prev_meta["file"]}">'
    if next_meta:
        rel += f'\n<link rel="next" href="{next_meta["file"]}">'

    def pager_link(m, cls, direction):
        if not m:
            return f'<span class="{cls} pager-empty"></span>'
        return (f'<a class="{cls}" href="{m["file"]}" rel="{direction}">'
                f'<span class="pager-dir">{"Previous" if direction == "prev" else "Next"}</span>'
                f'<span class="pager-title">{nav_title(m)}</span></a>')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
{head}{rel}
</head>
<body class="page-{meta['kind']}" data-force="{meta['force']}">
{TOPBAR.format(target="text", mark=wheel("mark", variant="mark"), controls=FONT_CONTROLS)}
<main id="text" class="book-text">
{chapter_head(meta)}
{body}
</main>
<nav class="pager" aria-label="Pages">
  {pager_link(prev_meta, "pager-prev", "prev")}
  <a class="pager-toc" href="/azeroth/">Contents</a>
  {pager_link(next_meta, "pager-next", "next")}
</nav>
{FOOTER.format(transparency=TRANSPARENCY, fan=FAN_NOTE)}
<script src="/js/reader-font.js"></script>
</body>
</html>
"""


def render_cover(title, intro, date, pages, blurb, total_words):
    desc = ("Forty-four spells from the Warcraft games, from Polymorph to Army of the Dead, each set "
            "beside the real magic, myth or rite it echoes, traced to a dated source from before "
            "1800. An unofficial fan work, free to read online.")
    url = f"{SITE_URL}{BASE}"
    head = head_html(title, desc, url, "book")
    chapters = [p for p in pages if p["kind"] == "chapter"]
    n_spells = sum(1 for p in chapters for t in p["toc"] if t["num"])
    total_min = minutes(total_words)
    reading = f"about {total_min // 60} h {total_min % 60:02d} min" if total_min >= 60 else f"about {total_min} min"
    # the intro paragraph: its first sentence under the title, the rest under that
    intro_html = md_inline(" ".join(intro))
    sub_main, _, sub_rest = intro_html.partition(". ")
    sub_html = f'<p class="cover-sub">{sub_main}.</p>' + (f'<p class="cover-sub2">{sub_rest}</p>' if sub_rest else "")

    groups = [("front", "Before the spells"),
              ("chapter", f"The {len(chapters)} chapters" if len(chapters) != 9 else "The nine chapters"),
              ("back", "At the back")]
    toc = []
    for kind, label in groups:
        items = []
        for p in (p for p in pages if p["kind"] == kind):
            if kind == "chapter":
                entries = "".join(toc_item(f'{p["file"]}#{t["id"]}', t) for t in p["toc"])
                sub = f'<ol class="toc-entries">{entries}</ol>' if entries else ""
            else:
                entries = ' <span class="sep" aria-hidden="true">·</span> '.join(
                    f'<a href="{p["file"]}#{sid}">{text}</a>' for sid, text in p["heads"])
                sub = f'<p class="toc-sections">{entries}</p>' if entries else ""
            force = f' data-force="{p["force"]}"' if kind == "chapter" else ""
            items.append(
                f'<li{force}><a class="toc-row" href="{p["file"]}"><span class="toc-num">{p["num"]}</span>'
                f'<span class="toc-title">{p["name"]}</span>'
                f'<span class="toc-time">{minutes(p["words"])} min</span></a>{sub}</li>')
        toc.append(f'<h3 class="toc-group">{label}</h3><ol class="toc toc-{kind}">{"".join(items)}</ol>')

    ld = {
        "@context": "https://schema.org",
        "@type": "Book",
        "name": title,
        "alternativeHeadline": plain(intro_html),
        "author": {"@type": "Person", "name": AUTHOR, "url": f"{SITE_URL}/"},
        "datePublished": date.isoformat(),
        "inLanguage": "en",
        "url": url,
        "bookFormat": "https://schema.org/EBook",
        "isAccessibleForFree": True,
        "genre": "Fan fiction reference",
        "hasPart": [{"@type": "Chapter", "name": nav_title(p), "url": f"{url}{p['file']}"} for p in pages],
    }
    ld_json = json.dumps(ld, ensure_ascii=False).replace("</", "<\\/")
    front = (f'---\nlayout: null\ntitle: "{title}"\n'
             f'description: "{desc}"\n'
             f"lang: en\ndate_published: {date.isoformat()}\nfeed_category: Book\n---\n")
    first = pages[0]["file"]
    date_label = f"{date.day} {date.strftime('%B')} {date.year}"
    return front + "{% raw %}" + f"""<!DOCTYPE html>
<html lang="en">
<head>
{head}
<script type="application/ld+json">{ld_json}</script>
</head>
<body class="page-cover" data-force="book">
<a class="skip-link" href="#contents">Skip to the contents</a>
<header class="topbar topbar-cover">
  <a class="topbar-back" href="/">← Febuse</a>
</header>
<div class="cover">
  <div class="cover-inner">
    {wheel("cover-wheel", variant="cover")}
    <h1>{title}</h1>
    {sub_html}
    <p class="cover-byline"><span>{AUTHOR}</span><span class="by-sep" aria-hidden="true"> · </span><span>{date_label}</span></p>
  </div>
</div>
<main id="contents" class="book-text cover-main">
{EPIGRAPH}
<p class="cover-blurb">{blurb}</p>
<p class="cover-actions"><a class="btn-begin" href="{first}">Begin reading</a></p>
<p class="cover-facts">{len(chapters)} chapters · {n_spells} spells · {total_words:,} words · {reading}</p>
<p class="cover-note">{TRANSPARENCY_COVER}</p>
<p class="cover-note cover-fan">{FAN_NOTE}</p>
<h2 class="contents-title">Contents</h2>
{"".join(toc)}
</main>
<footer class="book-foot">
  <p class="foot-links"><a href="/">Febuse</a> · <a href="/privacy/">Privacy</a> · <a href="/feed.xml">RSS</a></p>
</footer>
</body>
</html>
""" + "{% endraw %}\n"


# ----------------------------------------------------------------- build

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC, help="the book's Markdown file")
    args = ap.parse_args()
    if not os.path.isfile(args.src):
        sys.stderr.write(f"ERROR: missing {args.src}\n")
        return 1
    with open(args.src, encoding="utf-8") as fh:
        title, date, intro, sections = parse_book(fh.read())

    pages = []
    for s in sections:
        meta = page_meta(s["heading"])
        meta["html"] = tag_terms(md_to_html(s["md"]))
        pages.append(meta)
    chapter_files = {p["num"]: p["file"] for p in pages if p["kind"] == "chapter"}

    total_words = 0
    for p in pages:
        p["lede"], p["body"], p["toc"], p["heads"] = build_body(p["html"], p, chapter_files)
        p["words"] = word_count(p["html"])
        total_words += p["words"]
    files = {
        "spells": {t["num"]: p["file"] for p in pages for t in p["toc"] if t["num"]},
        "chapters": chapter_files,
        "appendices": {p["num"]: p["file"] for p in pages if p["kind"] == "back"},
        "before": FRONT["Before you cast"] + ".html",
    }
    blurb = ""
    for p in pages:
        p["body"] = inline_pass(p["body"], p["file"], files)
        check_quotes(p["body"], p["file"])
        if p["file"] == FRONT["How to read this book"] + ".html":
            blurb = re.search(r'<p class="lede">(.*?)</p>', p["body"], re.S).group(1)

    for i, p in enumerate(pages):
        prev_meta = pages[i - 1] if i > 0 else None
        next_meta = pages[i + 1] if i + 1 < len(pages) else None
        html = render_page(p, p["body"], prev_meta, next_meta, description(p["lede"]))
        with open(os.path.join(BOOK_DIR, p["file"]), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(html)

    with open(os.path.join(BOOK_DIR, "index.html"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render_cover(title, intro, date, pages, blurb, total_words))

    with open(DATA_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump([{"file": p["file"], "title": nav_title(p), "kind": p["kind"]} for p in pages],
                  fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # stale pages: every .html here is generated, so anything not in the book goes
    kept = {p["file"] for p in pages} | {"index.html"}
    for name in os.listdir(BOOK_DIR):
        if name.endswith(".html") and name not in kept:
            os.remove(os.path.join(BOOK_DIR, name))

    # link audit: every in-book href must hit a page and, with a #fragment, an id
    ids = {}
    for name in kept:
        with open(os.path.join(BOOK_DIR, name), encoding="utf-8") as fh:
            ids[name] = (fh.read(), set())
        ids[name][1].update(re.findall(r'\bid="([^"]+)"', ids[name][0]))
    broken = []
    for name, (text, _own) in ids.items():
        for href in re.findall(r'href="([^"]*)"', text):
            if href.startswith(("http", "/", "mailto:")):
                continue
            target, _, frag = href.partition("#")
            target = target or name
            if target not in ids or (frag and frag not in ids[target][1]):
                broken.append(f"{name}: {href!r}")
    n_spells = sum(1 for p in pages for t in p["toc"] if t["num"])
    print(f"pages written: {len(pages)} + index.html ({n_spells} spells)")
    print(f"words:         {total_words:,} (~{minutes(total_words)} min)")
    check_font_coverage([os.path.join(BOOK_DIR, name) for name in sorted(kept)])
    if broken:
        print("BROKEN LINKS:")
        for b in broken:
            print("  ", b)
        return 1
    print("link audit:    clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
