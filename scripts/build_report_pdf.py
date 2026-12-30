#!/usr/bin/env python3
"""Compile a markdown report into a PDF next to it (default: docs/REPORT.md -> docs/REPORT.pdf).

    pip install pypandoc_binary        # bundles pandoc; the LaTeX engine `tectonic` must be on the PATH
    python scripts/build_report_pdf.py [docs/REPORT.md]

Two things are changed on the way, only in a temporary copy, so the markdown stays GitHub-friendly:
  * the collapsible <details> blocks (review questions) are opened up into plain sections,
  * image paths are resolved relative to docs/ (the report refers to ../results/figures/).
"""

import re
import sys
import tempfile
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "docs" / "REPORT.md"
OUT = SRC.with_suffix(".pdf")

# Pandoc's markdown with the GitHub behaviours the report relies on: lists may follow a paragraph directly,
# and ^ / ~ / $ in ordinary text are not maths or super/subscripts.
READER = "markdown+pipe_tables+backtick_code_blocks+lists_without_preceding_blankline-smart-superscript-subscript-tex_math_dollars"

# Let long lines inside code blocks wrap instead of running off the page.
HEADER = r"""
\usepackage{fvextra}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\}}
\fvset{breaklines=true}
\usepackage{float}
\usepackage{enumitem}
\setlist{itemsep=2pt}
"""


def expand_details(text: str) -> str:
    """<details><summary>Title</summary> ... </details>  ->  a bold line 'Title' followed by the content."""
    text = re.sub(r"<details>\s*<summary>(.*?)</summary>", r"**\1**\n", text, flags=re.S)
    return text.replace("</details>", "")


def main() -> None:
    text = expand_details(SRC.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        header = Path(tmp) / "header.tex"
        header.write_text(HEADER)
        pypandoc.convert_text(
            text, "pdf", format=READER, outputfile=str(OUT), cworkdir=str(SRC.parent),
            extra_args=[
                "--pdf-engine=tectonic", "--toc", "--toc-depth=2",
                "-V", "geometry:margin=2.2cm", "-V", "fontsize=10pt", "-V", "colorlinks=true",
                "-V", "linkcolor=blue", "-V", "urlcolor=blue",
                f"--include-in-header={header}", f"--resource-path={SRC.parent}",
            ],
        )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
