"""Make a PDF of the report in Teddy's format: A4, 1-inch margins, Arial 12, line spacing 1.5.

    python tools/build_report.py                 first: sections -> report/report_draft.md
    python tools/report_pdf.py                   report/report_draft.md -> report/report_draft.pdf
    python tools/report_pdf.py --md X --out Y    another markdown file

Needs the `markdown` package (`pip install markdown`) and Microsoft Edge or Google Chrome, which prints the
page to PDF. Notes (<!-- ... -->) are left out. The page count it prints includes the references, which do
not count towards Teddy's 20-page limit. The HTML in the sections (figure widths w60/w80/w85, tables kept
on one page with class "keep", captions with class "cap") only has its effect here.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: A4; margin: 1in; }
html, body { margin: 0; padding: 0; }
body { font-family: Arial, sans-serif; font-size: 12pt; line-height: 1.5; color: #191919;
       overflow-wrap: anywhere; }
h1, h2, h3 { font-size: 12pt; margin: 0.9em 0 0.3em; page-break-after: avoid; }
h1 { margin-top: 0; text-align: center; }
p.sub { text-align: center; margin-top: 0; color: #555; }
p { margin: 0 0 0.5em; }
ul { margin: 0 0 0.5em; padding-left: 1.4em; }
li { margin: 0; }
p.cap { font-weight: bold; margin: 0.6em 0 0.2em; page-break-after: avoid; }
p.tnote { margin-top: 0.2em; }
p.eq { text-align: center; }
table { border-collapse: collapse; margin: 0 0 0.6em; font-size: 12pt; line-height: 1.5;
        max-width: 100%; }
tr { page-break-inside: avoid; }
.num td:not(:first-child), .num th { white-space: nowrap; }
.keep table { page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 1px 6px; vertical-align: top;
         overflow-wrap: break-word; word-break: normal; }
th { background: #f2f2f2; }
code { font-family: Arial, sans-serif; font-size: 12pt; }
figure { margin: 0.6em 0; page-break-inside: avoid; text-align: center; }
figure img { width: 100%; }
figure.w60 img { width: 55%; }
figure.w70 img { width: 66%; }
figure.w80 img { width: 75%; }
figure.w85 img { width: 85%; }
figcaption { font-size: 12pt; color: #444; text-align: left; }
.row { display: flex; gap: 0.12in; }
.row > div { flex: 1; }
.subcap { text-align: center; }
.check { background: #fff0a0; }
"""


def find_browser(given: str | None) -> str:
    for path in ([given] if given else BROWSERS):
        if path and Path(path).exists():
            return path
    sys.exit("no Edge or Chrome found; give its path with --browser")


def page_count(pdf: Path) -> int:
    counts = [int(c) for c in re.findall(rb"/Count (\d+)", pdf.read_bytes())]
    return max(counts, default=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", type=Path, default=REPORT / "report_draft.md", help="markdown file")
    ap.add_argument("--out", type=Path, help="PDF file (default: the markdown file's name with .pdf)")
    ap.add_argument("--browser", help="path to msedge.exe or chrome.exe")
    args = ap.parse_args()
    try:
        import markdown
    except ImportError:
        sys.exit("needs the markdown package: pip install markdown")

    md = args.md.resolve()
    out = (args.out or md.with_suffix(".pdf")).resolve()
    text = re.sub(r"<!--.*?-->", "", md.read_text(encoding="utf-8"), flags=re.S)  # notes for the editors
    figures = (REPORT / "figures").as_uri()
    for old, new in (('src="../figures/', f'src="{figures}/'), ('src="figures/', f'src="{figures}/'),
                     ("](../figures/", f"]({figures}/"), ("](figures/", f"]({figures}/")):
        text = text.replace(old, new)
    body = markdown.markdown(text, extensions=["tables", "sane_lists", "md_in_html"])
    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head>'
            f"<body>{body}</body></html>")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([find_browser(args.browser), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True, timeout=180)
    print(f"wrote {out}: {page_count(out)} pages, references included")


if __name__ == "__main__":
    main()
