#!/usr/bin/env python3
"""Figure: one simulated spectrum at ONE fixed scale, with its top-k matching reference spectra (by individual
RRUFF spectrum) stacked below. Uses the scan_net score files (no model run).

Usage (SCC):
    python plot_scale_top.py scan_net/scores_quartz_c*.npz --name quartz --scale 1.075 -o quartz_x1075_top10.png
    ... --repeat repeat_1      # a single repeat instead of the 6-repeat mean
"""
import argparse
import os
import re

import numpy as np

PAT = re.compile(r"^(.+?)_x([0-9.]+)_input\.csv$")
SIM, TRUE, OTHER = "#1f1f1f", "#f47230", "#257de0"
INK2 = "#6b6b6b"


def rid(f):
    m = re.search(r"([RX]\d{6})", str(f))
    nm = re.search(r"__(\d{3})__", str(f))
    return "%s%s" % (m.group(1) if m else str(f)[:20], ", %s nm" % nm.group(1) if nm else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--name", required=True, help="material = truth mineral, e.g. quartz")
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--repeat", default="ensemble", help="ensemble (mean of repeats) or e.g. repeat_1")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()

    hit = None
    for p in a.scores:
        z = np.load(p, allow_pickle=False)
        for i, n in enumerate(z["input_name"]):
            m = PAT.match(str(n))
            if m and m.group(1) == a.name and abs(float(m.group(2)) - a.scale) < 1e-6:
                hit = (z, i)
    if hit is None:
        raise SystemExit("no input %s_x%.3f in the given files" % (a.name, a.scale))
    z, i = hit
    reps = [str(r) for r in z["repeats"]]
    s = z["scores"][:, i, :].mean(axis=0) if a.repeat == "ensemble" else z["scores"][reps.index(a.repeat), i, :]
    x = z["input_spectra"][i]

    refs = np.load(os.path.join(str(z["cache_dir"]), "refs.npz"))
    R, lab, names, files, wn = (refs["tr_spectrum"], refs["tr_label"], refs["label_name"],
                                refs["tr_filename"], refs["wavenumber"])
    order = np.argsort(-s)[:a.topk]
    truth = np.array([names[l].strip().lower() == a.name.lower() for l in lab])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2})
    n = a.topk + 1
    gap = 1.3
    fig, ax = plt.subplots(figsize=(7.0, 0.85 + 0.62 * n))
    top = gap * (n - 1)
    ax.plot(wn, x + top, color=SIM, lw=1.4)
    ax.text(wn[-1], top + 0.55, "DFT %s, x%.3f  " % (a.name, a.scale), ha="right", va="bottom",
            fontsize=8.5, weight="bold", color=SIM)
    for k, j in enumerate(order, 1):
        y0 = gap * (n - 1 - k)
        col = TRUE if truth[j] else OTHER
        ax.plot(wn, x + y0, color="0.75", lw=0.7, zorder=1)
        ax.plot(wn, R[j] / max(R[j].max(), 1e-12) + y0, color=col, lw=1.1, zorder=2)
        ax.text(wn[-1], y0 + 0.55, "%d. %s [%s]  %.2f  " % (k, names[lab[j]], rid(files[j]), s[j]),
                ha="right", va="bottom", fontsize=7.8, color="#1f1f1f")
    ax.set_yticks([])
    ax.set_xlim(wn[0], wn[-1])
    ax.set_xlabel("Raman shift (cm$^{-1}$)")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    nt = int(truth[order].sum())
    who = "mean of %d repeats" % len(reps) if a.repeat == "ensemble" else a.repeat
    ax.set_title("Contrastive network (%s), %s scaled x%.3f: top %d RRUFF spectra\n"
                 "orange = %s (%d of %d), blue = other minerals, grey = DFT spectrum for comparison"
                 % (who, a.name, a.scale, a.topk, a.name, nt, a.topk), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("wrote %s  (%d of top %d are %s)" % (a.out, nt, a.topk, a.name))


if __name__ == "__main__":
    main()
