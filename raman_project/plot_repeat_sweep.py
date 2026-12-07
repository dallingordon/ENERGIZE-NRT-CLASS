#!/usr/bin/env python3
"""Figure: blind network sweep for ONE trained repeat (default repeat_1), all three materials.

One panel per material: the simulated spectrum at the scale where its best-matching reference scored highest
(blue) over that reference spectrum (orange), plus the top-3 minerals (best score over all scales) as text.

Usage (SCC, after scan_network.qsub):
    python plot_repeat_sweep.py scan_net/scores_*_c*.npz --repeat repeat_1 -o repeat1_sweep.png
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np

PAT = re.compile(r"^(.+?)_x([0-9.]+)_input\.csv$")
ORDER = ["silicon", "diamond", "quartz"]
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2 = "#1f1f1f", "#6b6b6b"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--repeat", default="repeat_1")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("-o", "--out", default="repeat1_sweep.png")
    a = ap.parse_args()

    g = defaultdict(lambda: {"S": [], "X": [], "scales": []})
    cache_dir = None
    for p in a.scores:
        z = np.load(p, allow_pickle=False)
        cache_dir = cache_dir or str(z["cache_dir"])
        reps = [str(r) for r in z["repeats"]]
        ri = reps.index(a.repeat)
        for i, n in enumerate(z["input_name"]):
            m = PAT.match(str(n))
            g[m.group(1)]["S"].append(z["scores"][ri, i, :])
            g[m.group(1)]["X"].append(z["input_spectra"][i])
            g[m.group(1)]["scales"].append(float(m.group(2)))

    refs = np.load(os.path.join(cache_dir, "refs.npz"))
    R, lab, names, files, wn = (refs["tr_spectrum"], refs["tr_label"], refs["label_name"],
                                refs["tr_filename"], refs["wavenumber"])
    classes = np.unique(lab)
    idx = [np.where(lab == c)[0] for c in classes]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

    mats = [m for m in ORDER if m in g]
    fig, axes = plt.subplots(len(mats), 1, figsize=(7.0, 2.3 * len(mats)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, mats):
        o = np.argsort(g[name]["scales"])
        scales = np.asarray(g[name]["scales"])[o]
        S = np.asarray(g[name]["S"])[o]          # [scale, ref]
        X = np.asarray(g[name]["X"])[o]          # [scale, wn]
        best_ref = S.max(axis=0)
        j = int(best_ref.argmax())
        si = int(S[:, j].argmax())
        per_min = np.array([best_ref[v].max() for v in idx])
        per_min_s = [scales[S[:, v].max(axis=1).argmax()] for v in idx]
        om = np.argsort(-per_min)
        truth = [k for k, c in enumerate(classes) if names[c].strip().lower() == name]
        rank = int(np.where(om == truth[0])[0][0]) + 1 if truth else None

        ax.plot(wn, R[j] / max(R[j].max(), 1e-12), color=ORANGE, lw=1.3,
                label="RRUFF %s (%s)" % (names[lab[j]], re.search(r"([RX]\d{6})", str(files[j])).group(1)
                                         if re.search(r"([RX]\d{6})", str(files[j])) else "ref"))
        ax.plot(wn, X[si], color=BLUE, lw=1.3, label="DFT %s, x%.3f" % (name, scales[si]))
        ax.set_ylim(-0.03, 1.12)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
        lines = ["%s: rank %s of %d" % (name.capitalize(), rank, len(classes))]
        for k, c in enumerate(om[:a.top], 1):
            lines.append("%d. %s  %.2f @x%.3f" % (k, names[classes[c]], per_min[c], per_min_s[c]))
        ax.text(0.88, 0.97, "\n".join(lines), transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=INK, family="monospace")
    axes[-1].set_xlabel("Raman shift (cm$^{-1}$)")
    fig.suptitle("Contrastive network, %s only: blind scale sweep x1.000-1.100 (step 0.005)\n"
                 "each reference keeps its best score over all scales" % a.repeat, fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
