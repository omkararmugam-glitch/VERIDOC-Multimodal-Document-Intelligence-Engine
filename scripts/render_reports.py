"""Render trusted release Markdown to paginated, searchable local PDF files."""
from pathlib import Path
import io

import pymupdf
from markdown_it import MarkdownIt

ROOT=Path(__file__).resolve().parents[1]
CSS="""
body {font-family: sans-serif; font-size: 10pt; color: #172c3b; line-height: 1.32;}
h1 {font-family: sans-serif; font-size: 23pt; line-height: 1.14; color: #174c69; margin: 12pt 0 20pt;}
h2 {font-size: 15pt; color: #174c69; margin: 16pt 0 7pt; page-break-after: avoid;}
h3 {font-size: 12pt; color: #24566b; margin: 12pt 0 5pt; page-break-after: avoid;}
p {margin: 0 0 8pt;}
table {width: 100%; border-collapse: collapse; font-size: 9pt; margin: 6pt 0 12pt;}
th {font-weight: bold; color: #17384c;}
th, td {border: 0.5pt solid #b8c9d0; padding: 4pt; text-align: left; vertical-align: top;}
img {max-width: 100%; width: 100%; margin: 8pt 0;}
a {color: #245f82; text-decoration: underline;}
li {margin-bottom: 4pt;} code {font-family: monospace;}
"""


def render(filename, destination):
    source=(ROOT/filename).read_text(encoding="utf-8-sig")
    html=MarkdownIt("commonmark",{"html":False}).enable("table").render(source)
    story=pymupdf.Story(html=html,user_css=CSS,archive=pymupdf.Archive(str(ROOT)))
    page=pymupdf.paper_rect("a4")
    content=pymupdf.Rect(45,48,page.width-45,page.height-52)
    buffer=io.BytesIO()
    writer=pymupdf.DocumentWriter(buffer)
    story.write(writer,lambda number,filled:(page,content,None))
    writer.close()
    with pymupdf.open(stream=buffer.getvalue(),filetype="pdf") as document:
        document.set_metadata({"title":source.splitlines()[0].lstrip("# "),"subject":"VERIDOC local research release"})
        for index,item in enumerate(document,1):
            item.insert_text((45,page.height-27),"VERIDOC  |  Research baseline",fontsize=8,color=(.26,.37,.44))
            item.insert_text((page.width-75,page.height-27),f"{index} / {len(document)}",fontsize=8,color=(.26,.37,.44))
        document.save(ROOT/destination,garbage=4,deflate=True)
        print(f"{destination}: {len(document)} pages")


if __name__=="__main__":
    render("PAPER_DRAFT.md","VERIDOC_Research_Paper.pdf")
    render("TECHNICAL_REPORT.md","VERIDOC_Technical_Report.pdf")
