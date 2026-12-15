"""Rerun notebook cells and save each matplotlib figure they draw as JSON (panels, lines, bars, points, labels),
so the blog can redraw the same figure with hover values (scripts/blog/hover_template.html).

    python scripts/blog/fig_to_json.py <notebook> <out_dir> <cell,cell,...> [name=cell:k ...]

Cells run in order in the notebook's own folder. `name=cell:k` saves the k-th figure (0-based) drawn by that cell.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex
from matplotlib.container import BarContainer
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.lines import Line2D


def num(v):
    v = float(v)
    return None if not np.isfinite(v) else float(f"{v:.5g}")


def label_ok(s):
    return s and not s.startswith("_")


def tex(s):
    """matplotlib mathtext -> plain text, for the few labels that use it."""
    if not s:
        return ""
    rep = {r"$M_{low}$": "low-magnitude mask", r"$M_{prin}$": "principal mask", "$k$": "k", r"\|": "‖", r"\Delta": "Δ",
           r"\sigma": "σ", r"\theta": "θ", r"\times": "×", r"\cap": "∩", "$": "", "{": "", "}": "", r"\mathrm": "", "\\": ""}
    for a, b in rep.items():
        s = s.replace(a, b)
    return s


def dash(ls):
    return {"--": "6 4", "dashed": "6 4", ":": "2 3", "dotted": "2 3", "-.": "6 3 2 3", "dashdot": "6 3 2 3"}.get(ls, "")


def axis_json(ax, fig):
    x0, y0, w, h = ax.get_position().bounds
    out = {"box": [x0, 1 - y0 - h, w, h], "title": tex(ax.get_title()), "xlabel": tex(ax.get_xlabel()),
           "ylabel": tex(ax.get_ylabel()), "xlim": [num(v) for v in ax.get_xlim()], "ylim": [num(v) for v in ax.get_ylim()],
           "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
           "xticks": [[num(t), tex(l.get_text())] for t, l in zip(ax.get_xticks(), ax.get_xticklabels())
                      if ax.get_xlim()[0] - 1e-9 <= t <= ax.get_xlim()[1] + 1e-9],
           "yticks": [[num(t), tex(l.get_text())] for t, l in zip(ax.get_yticks(), ax.get_yticklabels())
                      if min(ax.get_ylim()) - 1e-9 <= t <= max(ax.get_ylim()) + 1e-9],
           "lines": [], "bars": [], "points": [], "texts": []}
    in_bars = set()
    for c in ax.containers:
        if isinstance(c, BarContainer):
            rects = []
            for p in c.patches:
                in_bars.add(id(p))
                rects.append([num(p.get_x()), num(p.get_y()), num(p.get_width()), num(p.get_height())])
            p0 = c.patches[0] if c.patches else None
            out["bars"].append({"label": c.get_label() if label_ok(c.get_label()) else "",
                                "color": to_hex(p0.get_facecolor()) if p0 else "#888",
                                "colors": [to_hex(p.get_facecolor()) for p in c.patches],
                                "alphas": [num(p.get_alpha() if p.get_alpha() is not None else p.get_facecolor()[3]) for p in c.patches],
                                "hatch": bool(p0 and p0.get_hatch()), "rects": rects,
                                "horizontal": bool(getattr(c, "orientation", "vertical") == "horizontal")})
    for ln in ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if len(x) == 0 or not ln.get_visible():
            continue
        tr = ln.get_transform()
        # axhline / axvline live in axes coordinates on one side
        if tr != ax.transData and len(x) == 2:
            if np.allclose(x, [0, 1]):
                x = np.array(ax.get_xlim())
            elif np.allclose(y, [0, 1]):
                y = np.array(ax.get_ylim())
        lw = ln.get_linewidth()
        out["lines"].append({"label": ln.get_label() if label_ok(ln.get_label()) else "", "color": to_hex(ln.get_color()),
                             "dash": dash(ln.get_linestyle()), "width": num(lw), "alpha": num(ln.get_alpha() or 1),
                             "marker": ln.get_marker() not in (None, "None", "", " "),
                             "x": [num(v) for v in x], "y": [num(v) for v in y]})
    for col in ax.collections:
        if isinstance(col, PathCollection):
            off = col.get_offsets()
            if len(off) == 0:
                continue
            fc = col.get_facecolors()
            out["points"].append({"label": col.get_label() if label_ok(col.get_label()) else "",
                                  "color": to_hex(fc[0]) if len(fc) else "#888",
                                  "colors": [to_hex(c) for c in fc] if len(fc) > 1 else None,
                                  "alpha": num(col.get_alpha() or (fc[0][3] if len(fc) else 1)),
                                  "xy": [[num(a), num(b)] for a, b in np.asarray(off)]})
        elif isinstance(col, PolyCollection):   # fill_between bands
            for path in col.get_paths():
                v = path.vertices
                out["lines"].append({"label": "", "color": to_hex(col.get_facecolor()[0]), "band": True,
                                     "alpha": num(col.get_alpha() or 0.2), "x": [num(a) for a in v[:, 0]], "y": [num(b) for b in v[:, 1]]})
    for t in ax.texts:
        if t.get_text().strip():
            out["texts"].append(t.get_text())
    return out


def fig_json(fig):
    axes = [a for a in fig.axes if a.get_visible() and a.axison]
    legend = []
    seen = set()
    for lg in list(fig.legends) + [a.get_legend() for a in fig.axes if a.get_legend()]:
        for h, t in zip(lg.legend_handles, lg.get_texts()):
            col = None
            if isinstance(h, Line2D):
                col, d = to_hex(h.get_color()), dash(h.get_linestyle())
            else:
                try:
                    col, d = to_hex(h.get_facecolor()), ""
                except Exception:
                    d = ""
            if tex(t.get_text()) in seen:
                continue
            seen.add(tex(t.get_text()))
            legend.append({"label": tex(t.get_text()), "color": col, "dash": d,
                           "kind": "line" if isinstance(h, Line2D) else "box",
                           "hatch": bool(getattr(h, "get_hatch", lambda: None)())})
    w, h = fig.get_size_inches()
    texts = [{"x": num(tt.get_position()[0]), "y": num(1 - tt.get_position()[1]), "text": tex(tt.get_text())}
             for tt in fig.texts if tt.get_text().strip()]
    for a in axes:   # row labels drawn as text in an axis that is switched off
        pass
    for a in fig.axes:
        if not a.axison:
            for tt in a.texts:
                x0, y0, w0, h0 = a.get_position().bounds
                texts.append({"x": num(x0 + w0 / 2), "y": num(1 - y0 - h0 / 2), "text": tex(tt.get_text())})
    return {"size": [num(w), num(h)], "texts": texts, "suptitle": tex(fig._suptitle.get_text()) if fig._suptitle else "",
            "legend": legend, "axes": [axis_json(a, fig) for a in axes]}


def main():
    nb, out_dir, cells = sys.argv[1], sys.argv[2], [int(c) for c in sys.argv[3].split(",")]
    want = dict(a.split("=") for a in sys.argv[4:])
    nb = os.path.abspath(nb); out_dir = os.path.abspath(out_dir); os.makedirs(out_dir, exist_ok=True)
    src_cells = json.load(open(nb))["cells"]
    os.chdir(os.path.dirname(nb))
    ns, figs, cur = {"__name__": "__main__", "display": lambda *a, **k: None}, {}, [None]

    def show(*a, **k):
        f = plt.gcf()
        figs.setdefault(cur[0], [])
        if f not in figs[cur[0]]:
            figs[cur[0]].append(f)
    plt.show = show
    for i in cells:
        cur[0] = i
        src = "".join(src_cells[i]["source"])
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
        print("running cell", i, flush=True)
        exec(compile(src, f"cell{i}", "exec"), ns)
        for n in plt.get_fignums():   # figures a cell left open without plt.show()
            f = plt.figure(n)
            figs.setdefault(i, [])
            if f not in figs[i] and not any(f in v for v in figs.values()):
                figs[i].append(f)
    for name, spec in want.items():
        c, k = (int(v) for v in spec.split(":"))
        f = figs[c][k]
        json.dump(fig_json(f), open(os.path.join(out_dir, name + ".json"), "w"), separators=(",", ":"))
        f.savefig(os.path.join(out_dir, name + ".png"), dpi=70)
        print("saved", name, "from cell", c, "figure", k)


if __name__ == "__main__":
    main()
