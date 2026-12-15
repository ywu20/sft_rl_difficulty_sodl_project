"""Build the Brightspace backup from the course-repo post.

python3 brightspace.py <course repo> <out dir>
Writes <out>/<SLUG>_report.html (one self-contained file) and <out>/<SLUG>_source.zip.
"""
import base64, html, os, re, subprocess, sys, tempfile, zipfile

S = "2026-12-15-tw3196-difficulty-sft-rl"
REPO, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
post = open(os.path.join(REPO, "_posts", S + ".md")).read()
bib = os.path.join(REPO, "assets", "bibliography", S + ".bib")
IMG = os.path.join(REPO, "assets", "img", S)
HTM = os.path.join(REPO, "assets", "html", S)
tmp = tempfile.mkdtemp()

# front matter
end = post.index("\n---", 4)
fm, body = post[4:end], post[end + 4:]
title = re.search(r"^title:\s*(.*)$", fm, re.M).group(1).strip().strip('"')
desc = re.search(r"^description:\s*(.*)$", fm, re.M).group(1).strip().strip('"')
authors = re.findall(r"^\s*- name:\s*(.*)$", fm.split("authors:")[1].split("bibliography:")[0], re.M)

# mask viewer with its data inlined, so it runs from a file or a data: URL
mv = open(os.path.join(HTM, "mask_viewer.html")).read()
data = {m: base64.b64encode(open(os.path.join(HTM, f"masks_{m}.bin"), "rb").read()).decode()
        for m in ["q", "k", "v", "o", "gate", "up", "down"]}
js = "const MASK_DATA = {" + ",".join(f'"{m}":"data:application/octet-stream;base64,{b}"' for m, b in data.items()) + "};\n"
old = "fetch(`masks_${mod}.bin`)"
assert mv.count(old) == 1
mv = mv.replace(old, "fetch(MASK_DATA[mod])").replace("<script>", "<script>\n" + js, 1)
open(os.path.join(tmp, "mask_viewer.html"), "w").write(mv)
iframe_src = {f: os.path.join(HTM, f) for f in os.listdir(HTM) if f.endswith(".html")}
iframe_src["mask_viewer.html"] = os.path.join(tmp, "mask_viewer.html")

# figures: include + caption div -> <figure>
def fig(m):
    path = os.path.join(REPO, m.group(1))
    cap = m.group(2) or ""
    return f'<figure><img src="{path}" alt=""><figcaption>{cap}</figcaption></figure>'
body = re.sub(r'\{% include figure\.liquid path="([^"]+)"[^%]*%\}\s*(?:<div class="caption">(.*?)</div>)?', fig, body, flags=re.S)
leftover = re.findall(r"<div class=\"caption\">", body)
body = body.replace('<div class="caption">', '<div class="caption">')  # mermaid caption stays as is

# iframes
embeds = []
def _emb(m):
    embeds.append(iframe_src[m.group(1)]); return f'data-embed="{len(embeds)-1}"'
body = re.sub(r"src=\"\{\{ '[^']*/([^/']+\.html)' \| relative_url \}\}\"", _emb, body)
# citations
body = re.sub(r'<d-cite key="([^"]+)"></d-cite>', lambda m: "[" + "; ".join("@" + k.strip() for k in m.group(1).split(",")) + "]", body)
# mermaid -> <pre class="mermaid">
body = re.sub(r"```mermaid\n(.*?)```", lambda m: '<pre class="mermaid">' + html.escape(m.group(1)) + "</pre>", body, flags=re.S)
# inline $$x$$ -> $x$ (pandoc reads $$ as display math); lines that are only $$ stay display
lines, in_disp = [], False
for ln in body.split("\n"):
    if ln.strip() == "$$":
        in_disp = not in_disp
    elif not in_disp:
        ln = re.sub(r"\$\$(.+?)\$\$", lambda m: "$" + m.group(1).strip() + "$", ln)
    lines.append(ln)
body = "\n".join(lines)

md = os.path.join(tmp, "post.md")
open(md, "w").write(body + "\n\n## References\n\n::: {#refs}\n:::\n")
head = os.path.join(tmp, "head.html")
open(head, "w").write(
    '<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>\n'
    "<script>document.addEventListener('DOMContentLoaded',()=>mermaid.initialize({startOnLoad:true}));</script>\n")
css = os.path.join(tmp, "style.css")
open(css, "w").write("""
body{max-width:900px;margin:40px auto;padding:0 20px;font:17px/1.65 Georgia,serif;color:#222}
header{border-bottom:1px solid #ddd;margin-bottom:2em;padding-bottom:1em}
h1.title{font-size:2.1em;line-height:1.2;margin-bottom:.3em}
p.subtitle{font-size:1.05em;color:#555;font-style:italic}
p.author{display:inline;margin-right:1.2em;font-family:Helvetica,Arial,sans-serif;font-size:.95em}
h2,h3,h4{font-family:Helvetica,Arial,sans-serif;margin-top:1.8em}
figure{margin:1.5em 0;text-align:center} figure img{max-width:100%}
figcaption,.caption{font-size:.85em;color:#555;text-align:left;margin-top:.4em}
table{border-collapse:collapse;margin:1em 0;font-size:.85em;width:100%} th,td{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left}
iframe{border:0} .l-page{margin:1.5em -60px}
pre.mermaid{text-align:center;background:none}
code{font-size:.9em} #refs{font-size:.9em}
""")
out_html = os.path.join(OUT, f"{S}_report.html")
cmd = ["pandoc", md, "-f", "markdown+tex_math_dollars+raw_html", "-t", "html5", "-s", "--embed-resources",
       "--mathml", "--citeproc", "--bibliography", bib, "--css", css, "--include-in-header", head,
       "--metadata", f"title={title}", "--metadata", f"subtitle={desc}", "--metadata", "link-citations=true",
       "--resource-path", REPO, "-o", out_html]
for a in authors:
    cmd += ["--metadata", f"author={a.strip()}"]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stderr[-3000:])
r.check_returncode()
h = open(out_html).read()
for i, f in enumerate(embeds):
    key = f'data-embed="{i}"'
    assert h.count(key) == 1, key
    h = h.replace(key, 'srcdoc="' + html.escape(open(f).read(), quote=True) + '"')
open(out_html, "w").write(h)
print("html", out_html, os.path.getsize(out_html) // 1024, "KB")

# source zip
zp = os.path.join(OUT, f"{S}_source.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for rel in [f"_posts/{S}.md", f"assets/bibliography/{S}.bib"]:
        z.write(os.path.join(REPO, rel), rel)
    for d in [f"assets/img/{S}", f"assets/html/{S}"]:
        for f in sorted(os.listdir(os.path.join(REPO, d))):
            z.write(os.path.join(REPO, d, f), f"{d}/{f}")
print("zip", zp, os.path.getsize(zp) // 1024, "KB")
