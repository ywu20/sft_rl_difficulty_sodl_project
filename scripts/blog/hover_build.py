"""Build one hover chart page from a figure JSON (scripts/blog/fig_to_json.py).

    python scripts/blog/hover_build.py <figure.json> <out.html> [max_cols] [note]
"""
import json
import os
import sys

src, out = sys.argv[1], sys.argv[2]
opt = {"maxCols": int(sys.argv[3]) if len(sys.argv) > 3 else 3}
if len(sys.argv) > 4:
    opt["note"] = sys.argv[4]
if len(sys.argv) > 5:
    opt["alphaNames"] = sys.argv[5].split("|")
tpl = open(os.path.join(os.path.dirname(__file__), "hover_template.html")).read()
fig = open(src).read()
html = tpl.replace("/*DATA*/null", fig).replace("/*OPT*/{}", json.dumps(opt))
open(out, "w").write(html)
print("wrote", out, os.path.getsize(out) // 1024, "KB")
