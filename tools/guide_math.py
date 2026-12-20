"""Render protected TeX as native MathML before MkDocs builds the search index."""
import re
from html import unescape

from latex2mathml.converter import convert
from mkdocs.exceptions import PluginError
from mkdocs.plugins import event_priority

_FORMULA = re.compile(
    r'<(?P<tag>span|div) class="arithmatex">\\[(\[](?P<tex>.*?)\\[)\]]</(?P=tag)>',
    re.DOTALL,
)
_DISPLAY_START = re.compile(r"(?m)^[ \t]*(?:\$\$[\t ]*$|\\\[)")
_RAW_TEX = re.compile(r"\\(?:frac|qquad|operatorname|mathrm|left|right)\b|\$\$")
_STYLE = """<style>
.md-typeset math{font-family:"Cambria Math","STIX Two Math","Latin Modern Math",math;font-size:1.1em}
.md-typeset .sr-equation{display:flex;align-items:center;justify-content:safe center;
  flex-wrap:wrap;gap:.9em .5em;overflow-x:auto;margin:1.25em 0;padding:.25em 0}
.md-typeset .sr-equation math{flex:none;margin:0;font-size:1.17em}
.md-typeset td math{white-space:nowrap}
@media(max-width:540px){.md-typeset .sr-equation math{font-size:1.02em}}
@media(max-width:365px){.md-typeset .sr-equation math{font-size:.87em}}
</style>"""


def _render(match):
    tex = unescape(match["tex"]).strip()
    if match["tag"] == "span":
        return convert(tex, display="inline")
    # Keep fractions intact. Wrap long identities at a top-level equality
    # or at the author's explicit spacing between independent expressions.
    parts = re.split(r"\\qquad|\n(?==)", tex)
    pieces = [convert(part.strip(), display="block") for part in parts if part.strip()]
    return '<div class="sr-equation" data-search-exclude>' + "".join(pieces) + "</div>"


@event_priority(100)
def on_page_content(html, *, page, **kwargs):
    """Reject lost or unconverted math, including two displays in one paragraph."""
    markers = _DISPLAY_START.findall(page.markdown)
    dollars = sum(marker.strip() == "$$" for marker in markers)
    expected = len(markers) - dollars // 2
    rendered = _FORMULA.sub(_render, html)
    prose = re.sub(r"<code\b[^>]*>.*?</code>", "", rendered, flags=re.DOTALL)
    if (dollars % 2 or rendered.count('class="sr-equation"') != expected
            or 'class="arithmatex"' in rendered or _RAW_TEX.search(prose)):
        raise PluginError(f"Check equation delimiters and blank lines in {page.file.src_uri}")
    return rendered


def on_post_page(output, **kwargs):
    """Include responsive formatting only on pages that use math."""
    if "<math " in output:
        return output.replace("</head>", _STYLE + "\n</head>", 1)
    return output
