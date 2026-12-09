#!/usr/bin/env python3
"""One-slide figure: contrastive network (one repeat, default repeat_1), blind scale sweep, top-5 per material.

Blind ranking, same as plot_repeat_sweep.py / scan_summary.py: every reference keeps its best score over all
scales (x1.000-1.100), every mineral keeps its best reference, minerals ranked by that score.
Three columns (Si, diamond, quartz): simulated spectrum at the winning scale on top, then the top-5 minerals,
each drawn with its best reference spectrum and the simulated spectrum (dashed) at that reference's best scale.

Usage (SCC, after scan_network.qsub; run from raman_project/):
    python network_slide.py scan_net/scores_*_c*.npz --repeat repeat_1 -o slides_baseline/network_repeat1.png
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np

PAT = re.compile(r"^(.+?)_x([0-9.]+)_input\.csv$")
ORDER = ["silicon", "diamond", "quartz"]
PRETTY = {"silicon": "Silicon", "diamond": "Diamond", "quartz": "Quartz"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
REF_COL, TRUTH_COL = "#2f6db5", "#c2412d"


def short_id(fname):
    m = re.search(r"([RX]\d{6})", str(fname))
    nm = re.search(r"__(\d{3})__", str(fname))
    return "%s%s" % (m.group(1) if m else "ref", ", %s nm" % nm.group(1) if nm else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--repeat", default="repeat_1")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--refs", default=None, help="override refs.npz (default: cache_dir stored in the scores)")
    ap.add_argument("-o", "--out", default="slides_baseline/network_repeat1.png")
    a = ap.parse_args()

    g = defaultdict(lambda: {"S": [], "X": [], "scales": []})
    cache_dir = None
    for p in a.scores:
        z = np.load(p, allow_pickle=False)
        cache_dir = cache_dir or str(z["cache_dir"])
        reps = [str(r) for r in z["repeats"]]
        ri = reps.index(a.repeat)
        for i, n in enumerate(z["input_name"]):
            m = PAT.match(os.path.basename(str(n)))
            g[m.group(1)]["S"].append(z["scores"][ri, i, :])
            g[m.group(1)]["X"].append(z["input_spectra"][i])
            g[m.group(1)]["scales"].append(float(m.group(2)))

    refs = np.load(a.refs or os.path.join(cache_dir, "refs.npz"))
    R, lab, names, files, wn = (refs["tr_spectrum"], refs["tr_label"], refs["label_name"],
                                refs["tr_filename"], refs["wavenumber"])
    classes = np.unique(lab)
    idx = [np.where(lab == c)[0] for c in classes]

    cols = []
    for name in [m for m in ORDER if m in g] + sorted(set(g) - set(ORDER)):
        o = np.argsort(g[name]["scales"])
        scales = np.asarray(g[name]["scales"])[o]
        S = np.asarray(g[name]["S"])[o]                 # [scale, ref]
        X = np.asarray(g[name]["X"])[o]                 # [scale, wn]
        best_ref = S.max(axis=0)                        # per reference, best over scales
        best_ref_si = S.argmax(axis=0)
        per_min = np.array([best_ref[v].max() for v in idx])
        per_min_j = [v[best_ref[v].argmax()] for v in idx]
        om = np.argsort(-per_min)
        truth = [k for k, c in enumerate(classes) if str(names[c]).strip().lower() == name]
        rank = int(np.where(om == truth[0])[0][0]) + 1 if truth else None
        top = []
        for k in om[:a.top]:
            j = per_min_j[k]
            top.append(dict(mineral=str(names[classes[k]]).strip(), score=per_min[k], j=j,
                            s=scales[best_ref_si[j]], x=X[best_ref_si[j]], truth=bool(truth and k == truth[0])))
        cols.append(dict(name=name, rank=rank, n=len(classes), top=top))
        print("%-8s %s: true mineral rank %s of %d | top %d: %s" % (
            name, a.repeat, rank, len(classes), a.top,
            ", ".join("%s %.2f @x%.3f" % (t["mineral"], t["score"], t["s"]) for t in top)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": MUTED})
    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    n_ok = sum(c["rank"] == 1 for c in cols)
    fig.text(0.03, 0.945, "Contrastive network: blind scale sweep (%s)" % a.repeat.replace("_", " "),
             fontsize=22, weight="bold", va="center")
    fig.text(0.03, 0.895, "Best score per mineral over ×1.000–1.100, no knowledge of the answer: "
             "%d of %d ranked #1 of %d minerals" % (n_ok, len(cols), cols[0]["n"]),
             fontsize=14, color=MUTED, va="center")

    nrow = 1 + a.top
    outer = fig.add_gridspec(1, len(cols), left=0.03, right=0.985, top=0.80, bottom=0.09, wspace=0.10)
    for ci, c in enumerate(cols):
        inner = outer[ci].subgridspec(nrow, 1, hspace=0.55)
        head = "%s  →  rank #%s" % (PRETTY.get(c["name"], c["name"]), c["rank"])
        for r in range(nrow):
            ax = fig.add_subplot(inner[r])
            ax.set_xlim(wn[0], wn[-1])
            ax.set_ylim(0, 1.15)
            ax.set_yticks([])
            for side in ("left", "right", "top"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(axis="x", labelbottom=(r == nrow - 1), length=0, labelsize=9)
            if r == 0:
                t0 = c["top"][0]
                ax.fill_between(wn, t0["x"], color=INK, alpha=0.08, lw=0)
                ax.plot(wn, t0["x"], color=INK, lw=1.2)
                ax.set_title(head, loc="left", fontsize=15, weight="bold",
                             color=TRUTH_COL if c["rank"] == 1 else INK, pad=16)
                ax.text(0, 1.04, "simulated, ×%.3f" % t0["s"], transform=ax.transAxes, fontsize=9.5,
                        color=MUTED, va="bottom")
                continue
            t = c["top"][r - 1]
            col = TRUTH_COL if t["truth"] else REF_COL
            ax.plot(wn, t["x"], color="#8c959f", lw=0.8, ls=(0, (3, 2)))
            ax.plot(wn, R[t["j"]] / max(R[t["j"]].max(), 1e-12), color=col, lw=1.2)
            ax.text(0, 1.04, "#%d %s" % (r, t["mineral"]), transform=ax.transAxes, fontsize=10.5,
                    weight="bold", color=col, va="bottom")
            ax.text(1, 1.04, "%.2f @×%.3f" % (t["score"], t["s"]), transform=ax.transAxes,
                    fontsize=9, color=MUTED, va="bottom", ha="right")
    fig.text(0.985, 0.025, "Raman shift (cm⁻¹)   |   red = true mineral   |   dashed = simulated at that "
             "reference's best scale   |   score = network similarity logit", fontsize=9.5, color=MUTED, ha="right")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=200, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
