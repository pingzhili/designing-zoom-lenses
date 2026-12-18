"""Build the local preview from the trusted zoom post using only Python's stdlib."""

from datetime import datetime
from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
POST = ROOT / "post/spec-to-glass-computational-zoom.md"
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.21/dist"


def frontmatter(source):
    """Read the post's flat YAML scalars and block list of tags."""
    _, header, body = source.split("---\n", 2)
    fields = {}
    for line in header.splitlines():
        if line.startswith("  - "):
            fields["tags"].append(line[4:].strip())
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if key == "tags":
            fields[key] = []
        else:
            fields[key] = json.loads(value) if value.startswith('"') else value
    return fields, body.replace("/blogs/zoom-optics/", "./")


# Consume code and math as complete tokens so their punctuation stays literal.
TOKEN = re.compile(
    r"`([^`]+)`|(\$\$.*?\$\$|\$[^$]+\$)|\[\^([\w-]+)\]|"
    r"\*\*(.+?)\*\*|\*([^*]+)\*|(?<!\w)_([^_]+)_(?!\w)", re.S
)


def inline(text, notes):
    def render(match):
        code, math, ref, bold, italic, emphasis = match.groups()
        if code:
            return f"<code>{escape(code)}</code>"
        if math:
            # Hugo's inline math render hook ends with a newline.
            return f'<span class="math-inline">{escape(math, quote=False)}</span>\n'
        if ref:
            number = notes[ref]
            return (f'<sup id="fnref:{number}"><a href="#fn:{number}" '
                    'class="footnote-ref" role="doc-noteref">'
                    f'{number}</a></sup>')
        tag = "strong" if bold else "em"
        content = inline(bold or italic or emphasis, notes)
        return f"<{tag}>{content}</{tag}>"

    parts = []
    start = 0
    for match in TOKEN.finditer(text):
        parts.append(escape(text[start:match.start()], quote=False).replace("'", "’"))
        parts.append(render(match))
        start = match.end()
    parts.append(escape(text[start:], quote=False).replace("'", "’"))
    return "".join(parts)


def table(lines, notes):
    def cells(line):
        return [s.strip().replace(r"\|", "|")
                for s in re.split(r"(?<!\\)\|", line.strip("|"))]

    align = []
    for spec in cells(lines[1]):
        if not re.fullmatch(r":?-+:?", spec):
            raise ValueError(f"Invalid table delimiter {spec}")
        align.append("center" if spec.startswith(":") and spec.endswith(":")
                     else "right" if spec.endswith(":") else "left")

    def row(line, tag):
        values = cells(line)
        if len(values) != len(align):
            raise ValueError(f"Unexpected table width in {line}")
        return "<tr>" + "".join(
            f'<{tag} class="{side}">{inline(value, notes)}</{tag}>'
            if value != "—" else f'<td class="{side}" aria-label="Not reported"></td>'
            for value, side in zip(values, align)
        ) + "</tr>"

    rows = "\n".join(row(line, "td") for line in lines[2:])
    return (f'<div class="zoom-table-scroll" tabindex="0"><table><thead>{row(lines[0], "th")}'
            f'</thead><tbody>{rows}</tbody></table></div>')


def article(body):
    # The post separates blocks with blank lines and wraps the article in a div.
    assets, wrapper, content = body.strip().split("\n\n", 2)
    if wrapper != '<div data-manifest="./data/manifest.json">' or not content.endswith("</div>"):
        raise ValueError("Expected the zoom manifest wrapper")
    blocks = re.split(r"\n[ \t]*\n+", content[:-6].strip())
    definitions = dict(re.findall(r"^\[\^([\w-]+)\]: (.+)$", content, re.M))
    notes = {key: i for i, key in enumerate(definitions, 1)}
    output = ['<div data-manifest="data/manifest.json">']
    for block in blocks:
        lines = block.splitlines()
        if block.startswith("[^"):
            continue
        if block.startswith(("<figure", "<section", "<video", "<img", "<details", "</details")):
            output.append(block)
        elif block == "---":
            output.append("<hr>")
        elif heading := re.fullmatch(r"(#{2,3}) (.+)", block):
            level = len(heading[1])
            slug = heading[2].lower().replace(" ", "-")
            output.append(f'<h{level} id="{slug}">{inline(heading[2], notes)}'
                          f'<a class="anchor" aria-hidden="true" href="#{slug}">#</a></h{level}>')
        elif block.startswith("$$") and block.endswith("$$"):
            output.append(f'<div class="math-display">{escape(block, quote=False)}</div>')
        elif block.startswith("|"):
            output.append(table(lines, notes))
        elif re.match(r"(?:[-*]|\d+\.) ", block):
            tag = "ol" if block[0].isdigit() else "ul"
            items = re.split(r"^(?:[-*]|\d+\.) ", block, flags=re.M)[1:]
            output.append(f"<{tag}>" + "\n".join(
                f"<li>{inline(item.strip(), notes)}</li>" for item in items
            ) + f"</{tag}>")
        else:
            output.append(f"<p>{inline(block, notes)}</p>")

    output.append("</div>")
    if definitions:
        output.append('<div class="footnotes" role="doc-endnotes"><hr><ol class="footnotes-list">')
        for key, value in definitions.items():
            number = notes[key]
            output.append(f'<li id="fn:{number}" class="footnote-item"><p>{inline(value, notes)}&#160;'
                          f'<a href="#fnref:{number}" class="footnote-backref" role="doc-backlink">'
                          '&#8617;&#xfe0e;</a></p></li>')
        output.append("</ol></div>")
    return assets, "\n".join(output)


def build():
    meta, body = frontmatter(POST.read_text(encoding="utf-8"))
    assets, content = article(body)
    title = escape(meta["title"])
    description = escape(meta["description"])
    date = datetime.fromisoformat(meta["date"])
    return rf"""<!doctype html>
<html lang="en-us" dir="ltr" class="kind-page">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="author" content="Pingzhi Li">
<meta name="description" content="{description}">
<title>{title}</title>
<link rel="preload" href="fonts/Newsreader.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="css/default.css">
<link rel="stylesheet" href="css/custom.css">
<script src="js/darkmode.js" defer></script>
<script src="js/footnotes.js" defer></script>
<link rel="icon" href="images/unc-logo.png" type="image/png">
<link rel="stylesheet" href="{KATEX}/katex.min.css" crossorigin="anonymous">
<script defer src="{KATEX}/katex.min.js" crossorigin="anonymous"></script>
<script defer src="{KATEX}/contrib/auto-render.min.js" crossorigin="anonymous"></script>
<script>
document.addEventListener("DOMContentLoaded", () => {{
  if (window.renderMathInElement) renderMathInElement(document.querySelector("article"), {{
    delimiters: [
      {{left: "$$", right: "$$", display: true}},
      {{left: "$", right: "$", display: false}}
    ],
    macros: {{"\\argmax": "\\operatorname*{{argmax}}", "\\argmin": "\\operatorname*{{argmin}}"}},
    throwOnError: false
  }});
}});
</script>
{assets}
</head>
<body>
<header>
  <div>
    <h1><a href="https://pingzhili.com/">Pingzhi Li</a></h1>
    <div class="header-controls">
      <div class="toggle-switch">
        <input type="checkbox" id="darkModeToggle" class="toggle-input" aria-label="Toggle dark mode">
        <label for="darkModeToggle" class="toggle-label"><span class="toggle-slider"></span></label>
      </div>
    </div>
  </div>
</header>
<main class="content-wrapper">
  <article class="content-container">
    <h1>{title}</h1>
    <h4>{description}</h4>
    <p class="author-date"><time datetime="{date.isoformat()}">{date:%B} {date.day}, {date.year}</time></p>
{content}
  </article>
</main>
<footer><div class="footer-content"><p>Webpage template borrows from <a href="https://darioamodei.com/">Dario Amodei</a>.</p></div></footer>
</body>
</html>
"""


if __name__ == "__main__":
    (ROOT / "index.html").write_text(build(), encoding="utf-8")
