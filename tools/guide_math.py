"""Render protected TeX as native MathML before MkDocs builds the search index."""
import re
from html import escape, unescape

from latex2mathml.converter import convert, convert_to_element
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
.md-typeset td math,.md-typeset td code{white-space:nowrap}
.md-typeset math[display=inline]{vertical-align:baseline}
@media(max-width:540px){.md-typeset .sr-equation math{font-size:1.02em}}
@media(max-width:365px){.md-typeset .sr-equation math{font-size:.87em}}
</style>"""


# Search strips MathML tags, which otherwise turns k squared into "k2".
# Index a linear text alternative and leave the native formula for browsers.
_EXPONENTS = {"2": "²", "−1": "⁻¹", "−6": "⁻⁶", "∗": "∗", "*": "∗", "′": "′"}


def _linear(element):
    items = [_linear(child) for child in element]
    if not items:
        return unescape(element.text or "")
    if element.tag == "msub":
        return f"{items[0]}[{items[1]}]"
    if element.tag == "msup":
        base, power = items
        if base == "e":
            return f"exp({power})"
        return base + _EXPONENTS.get(power, f"^({power})")
    if element.tag == "msubsup":
        return f"{items[0]}[{items[1]}]" + _EXPONENTS.get(items[2], f"^({items[2]})")
    if element.tag == "mfrac":
        return f"({items[0]})/({items[1]})"
    if element.tag == "msqrt":
        return "√(" + "".join(items) + ")"
    return "".join(items)


def _inline(tex):
    math = convert(tex, display="inline")
    label = escape(_linear(convert_to_element(tex)))
    body = math.replace("<mrow>", '<semantics><mrow data-search-exclude="">', 1)
    annotation = f'<annotation encoding="text/plain">{label}</annotation>'
    return body.replace("</math>", annotation + "</semantics></math>")


def _render(match):
    tex = unescape(match["tex"]).strip()
    # GitHub rejects operatorname and may interpret stars or escaped
    # punctuation as Markdown before its equation renderer runs.
    if any(token in tex for token in (r"\operatorname", "^*", r"\,", r"\{", r"\}")):
        raise PluginError(f"Use GitHub-compatible math in this expression: {tex}")
    if match["tag"] == "span":
        return _inline(tex)
    # Keep fractions intact. Wrap long identities at a top-level equality
    # or at the author's explicit spacing between independent expressions.
    parts = re.split(r"\\qquad|\n(?==)", tex)
    pieces = [convert(part.strip(), display="block") for part in parts if part.strip()]
    return '<div class="sr-equation" data-search-exclude>' + "".join(pieces) + "</div>"


# Earlier checks missed equations typed as prose, without any TeX delimiters.
_NON_PROSE = re.compile(r"<(math|pre|code|script|style)\b[^>]*>.*?</\1>", re.DOTALL)
_PLAIN_MATH = re.compile(
    r"\b(?:exp|sqrt|sin|cos|Im|Re|abs)\s*\(|\b(?:omega|rho|mu|alpha|gamma)\s*[=^]"
    r"|\b[A-Za-z]_[A-Za-z0-9]{1,3}\b|[A-Za-z0-9)]\^[-(A-Za-z0-9]"
    r"|\b(?:Vp|Vs|Dp|Ds|dt|[A-Za-z])\s*(?:=|>=|<=)\s*[^=]|[α-ω]\s*="
)


def _check_prose(html, path):
    text = unescape(re.sub(r"<[^>]+>", " ", _NON_PROSE.sub(" ", html)))
    found = _RAW_TEX.search(text) or _PLAIN_MATH.search(text)
    if found:
        raise PluginError(
            f"Possible unformatted equation {found.group()!r} in {path}. "
            "Typeset mathematics or mark literal code with backticks."
        )


@event_priority(100)
def on_page_content(html, *, page, **kwargs):
    """Reject lost or unconverted math, including two displays in one paragraph."""
    markers = _DISPLAY_START.findall(page.markdown)
    dollars = sum(marker.strip() == "$$" for marker in markers)
    expected = len(markers) - dollars // 2
    rendered = _FORMULA.sub(_render, html)
    # Some unsupported commands survive conversion as visible MathML text.
    if re.search(r"<m(?:i|o|text)\b[^>]*>[^<]*\\[a-zA-Z]+", rendered):
        raise PluginError(f"Unrendered command in MathML on {page.file.src_uri}")
    paragraphs = re.findall(r"<p>(.*?)</p>", rendered, re.DOTALL)
    for paragraph in set(paragraphs):
        if len(paragraph) > 80 and paragraphs.count(paragraph) >= 3:
            raise PluginError(f"Repeated paragraph on {page.file.src_uri}: {paragraph[:70]}")
    _check_prose(rendered, page.file.src_uri)
    if (dollars % 2 or rendered.count('class="sr-equation"') != expected
            or 'class="arithmatex"' in rendered):
        raise PluginError(f"Check equation delimiters and blank lines in {page.file.src_uri}")
    return rendered


def on_post_page(output, **kwargs):
    """Include responsive formatting only on pages that use math."""
    if "<math " in output:
        return output.replace("</head>", _STYLE + "\n</head>", 1)
    return output
