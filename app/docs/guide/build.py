import re, shutil, markdown, sys

src = open("/tmp/bookbuild/guide.md", encoding="utf-8").read()
for n in ("spectrum", "fpv", "decoders", "tscan", "firmware", "gpu_ok", "transmit"):
    try:
        shutil.copy(f"/tmp/book/{n}.png", f"/tmp/bookbuild/{n}.png")
    except FileNotFoundError:
        pass
body = markdown.markdown(src, extensions=["tables"])
body = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>',
              r'<figure><img src="\2"><figcaption>\1</figcaption></figure>', body)
body = re.sub(r"<p><strong>([^<]*)</strong></p>", r'<p class="sub">\1</p>', body)
heads = re.findall(r"<h1>(.*?)</h1>", body)
body = re.sub(r"<h1>", '<h1 class="ch">', body)
toc = "".join(f"<li>{h}</li>" for h in heads)
css = """
@page { size: Letter; margin: 0.7in 0.75in 0.8in; } @page :first { margin: 0; }
body { font-family: 'Segoe UI', 'DejaVu Sans', Arial, sans-serif; font-size: 10.5pt; color: #1d232b; line-height: 1.45; }
.cover { height: 10.9in; overflow: hidden; box-sizing: border-box; display: flex; flex-direction: column; justify-content: center; page-break-after: always;
  background: linear-gradient(160deg, #0f1720, #1c2b3a); color: #e8eef5; margin: 0; padding: 0 0.9in; }
.cover .kick { color: #5ec8ff; letter-spacing: 3px; font-size: 11pt; font-weight: 600; }
.cover h1 { font-size: 40pt; margin: 10px 0 6px; font-weight: 700; border: 0; }
.cover .sub { font-size: 15pt; color: #b8c6d4; }
.cover .ver { margin-top: 40px; font-size: 11pt; color: #8aa0b4; }
.cover .bar { height: 6px; width: 120px; background: #5ec8ff; border-radius: 3px; margin: 22px 0; }
.toc { page-break-after: always; }
.toc h2 { font-size: 22pt; color: #0f1720; }
.toc ol { font-size: 13pt; line-height: 2.1; padding-left: 0; list-style: none; }
.toc li { border-bottom: 1px dotted #b9c3cc; }
h1.ch { page-break-before: always; font-size: 21pt; color: #0f1720; border-bottom: 3px solid #5ec8ff; padding-bottom: 6px; }
h1.ch:first-of-type { page-break-before: auto; }
p.sub { font-size: 12pt; color: #155a80; font-weight: 700; margin: 16px 0 4px; page-break-after: avoid; }
ol { padding-left: 22px; } li { margin: 3px 0; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 10pt; }
th { background: #eaf3f9; text-align: left; } th, td { border: 1px solid #cfd8df; padding: 5px 8px; }
figure { margin: 10px 0 14px; page-break-inside: avoid; }
figure img { width: 100%; border: 1px solid #9aa7b2; border-radius: 4px; }
figcaption { font-size: 9pt; color: #5b6772; margin-top: 4px; font-style: italic; }
"""
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{css}</style></head><body>
<div class="cover"><div class="kick">RECEIVE AND TRANSMIT SDR</div><h1>HackRF Studio 2</h1>
<div class="sub">Step-by-step guide</div><div class="bar"></div>
<div class="ver">Version 2.1.0 &nbsp;·&nbsp; December 2026<br>HackRF One &nbsp;·&nbsp; Windows &nbsp;·&nbsp; standard and GPU editions</div></div>
<div class="toc"><h2>Contents</h2><ol>{toc}</ol></div>
{body}</body></html>"""
open("/tmp/bookbuild/guide.html", "w", encoding="utf-8").write(html)
