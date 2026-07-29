"""Render a Markdown report to PDF (pure Python: markdown + xhtml2pdf).
Usage: python scripts/make_pdf.py REPORT.md [--figures]"""
import os
import sys
import markdown
from xhtml2pdf import pisa

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CSS = """
@page { size: A4; margin: 1.6cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 8.5pt; line-height: 1.35; color:#111; }
h1 { font-size: 15pt; border-bottom: 2px solid #333; padding-bottom:3px; }
h2 { font-size: 11.5pt; margin-top: 14px; color:#1a1a1a; }
h3 { font-size: 10pt; color:#333; }
code { font-family: Courier, monospace; font-size: 8pt; background:#f2f2f2; }
pre { background:#f5f5f5; padding:6px; font-size:7.5pt; }
table { border-collapse: collapse; width:100%; margin:6px 0; }
th, td { border:0.5px solid #999; padding:2.5px 4px; font-size:7.5pt; text-align:left; }
th { background:#e8e8e8; }
img { max-width: 100%; }
"""


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "REPORT.md"
    add_figs = "--figures" in sys.argv
    src_path = os.path.join(HERE, src)
    with open(src_path) as f:
        text = f.read()
    html_body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    if add_figs:
        figs = ["setupA_explicit.png", "setupA_implicit.png", "setupB.png", "Msweep.png"]
        html_body += "<h2>Figures</h2>"
        for fn in figs:
            p = os.path.join(HERE, "figures", fn)
            if os.path.exists(p):
                html_body += f'<div><b>{fn}</b><br/><img src="{p}"/></div><br/>'
    html = f"<html><head><style>{CSS}</style></head><body>{html_body}</body></html>"
    out = os.path.splitext(src_path)[0] + ".pdf"
    with open(out, "wb") as f:
        pisa.CreatePDF(html, dest=f)
    print("wrote", out)


if __name__ == "__main__":
    main()
