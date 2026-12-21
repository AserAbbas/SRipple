"""Build the offline notebook previews from check_notebooks.py exports."""
import argparse
import base64
import json
from html import escape
from pathlib import Path

import mistune
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parents[1]
STYLE = """
body{margin:auto;padding:3vw 4vw 5em;max-width:1020px;font:16px/1.55 system-ui;color:#153653}
a,summary{color:#006766;text-underline-offset:3px}h1,h2,h3{line-height:1.24;letter-spacing:-.018em}
h1{font-size:1.95em}h2{font-size:1.48em;margin-top:2.3em;border-top:1px solid #bcd2db;padding-top:1em}
img{max-width:100%;height:auto}figure{margin:1.3em 0 2.5em}figcaption{font-size:.95em;color:#335776}
header{display:flex;gap:1em;align-items:center;flex-wrap:wrap;border-bottom:1px solid #bdd3da;padding-bottom:1em}
header img{width:184px}header span{color:#41617b}nav{display:flex;gap:.6em 1em;flex-wrap:wrap;margin:1em 0}
p,li,code{overflow-wrap:anywhere}code{background:#eef4f8;padding:1px 4px}details{border:1px solid #c7d9e0;padding:.7em 1em;margin:1em 0;border-radius:6px}
summary{cursor:pointer;font-weight:600}pre{font:14px/1.6 monospace;padding:12px;overflow:auto}
table{width:100%;border-collapse:collapse;display:block;overflow:auto}th,td{padding:5px;border-bottom:1px solid #ccd}
@media print{figure{break-inside:avoid}nav{display:none}}
"""
SIM = {
    1: ("profile.png", "Check layer boundaries and material values before calculating records."),
    2: ("geometry.png", "Check the distance from the source to the first and last receivers."),
    3: ("source.png", "Compare the applied force in time with its frequency content."),
    5: ("waterfall_group_0.png", "Follow each arrival across the array as distance increases."),
    6: ("dispersion_group_0.png", "Compare the picked phase velocities with the peaks in the dispersion image."),
}
SPLIT = {
    1: (("profile.png", "Check the layer boundaries and damping ratios before placing receivers."),),
    2: (("survey.png", "Check the source position and distance to the nearest receiver."),),
    4: (("components.png", "Use the frequency and offset in the title. The open circles in panels a and b mark the same response."),),
}


def image_source(file):
    return "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()


def preview(folder, name, dest, version):
    simulation = name == "synthetic_simulation"
    cells = json.loads((ROOT / "examples" / (name + ".ipynb")).read_text("utf8"))["cells"]
    logo = cells[0]["attachments"]["sripple.png"]["image/png"]
    markdown = mistune.create_markdown(escape=True, plugins=["table"])
    title = "Synthetic Simulation" if simulation else "Wavefield Decomposition"
    other, link = ("Wavefield Decomposition", "Decomposition-preview.html") if simulation else ("Synthetic Simulation", "Preview.html")
    fmt = HtmlFormatter(style="friendly")
    result = [f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} | SRipple {version}</title><style>{fmt.get_style_defs('.highlight')}{STYLE}</style></head>
<body><header><img alt="SRipple" src="data:image/png;base64,{''.join(logo)}"><span>{version} · {title} · Example results</span></header>
<nav><a href="../README.md#run-the-example">Installation</a><a href="../examples/{name}.ipynb" download>Download notebook</a>
<a href="{link}">{other}</a><a href="../METHODS.md">Methods and citations</a></nav>
<p>These figures come from a completed run. Expand the settings to see the inputs. Use JupyterLab to change them.</p>"""]
    number = 0
    heading = "General"
    inserted = set()
    for cell in cells:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            text = text.replace("![SRipple](attachment:sripple.png)", "")
            for line in text.splitlines():
                if line.startswith("## ") and line[3].isdigit():
                    number = int(line[3])
                if line.startswith("#"):
                    heading = line.lstrip("# ")
            result.append(markdown(text))
        elif not cell.get("metadata", {}).get("jupyter", {}).get("source_hidden"):
            result.append(f'<details><summary>Settings · {escape(heading)}</summary>' +
                          highlight(text, PythonLexer(), fmt) + '</details>')
        elif number not in inserted:
            plots = ((SIM[number],) if number in SIM else ()) if simulation else SPLIT.get(number, ())
            for filename, caption in plots:
                paths = [p for p in (folder / "outputs" / name).rglob(filename) if "dry_comparison" not in p.parts]
                if len(paths) != 1:
                    raise ValueError(f"Expected one {filename} for {name}, found {len(paths)}")
                result.append(f'<figure><img src="{image_source(paths[0])}" alt="{caption}"><figcaption>{caption}</figcaption></figure>')
            inserted.add(number)
    result.append("</body></html>")
    (ROOT / "docs" / dest).write_text("\n".join(result), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    record = json.loads((args.results / "report.json").read_text("utf8"))
    build = record["environment"]["sripple"]
    if f'version = "{build}"' not in (ROOT / "pyproject.toml").read_text("utf8"):
        parser.error("Run the notebook checks with this package version before generating previews.")
    preview(args.results, "synthetic_simulation", "Preview.html", build)
    preview(args.results, "wavefield_decomposition", "Decomposition-preview.html", build)

