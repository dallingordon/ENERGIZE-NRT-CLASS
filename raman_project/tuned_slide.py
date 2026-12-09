#!/usr/bin/env python3
"""One-slide figure: cosine baseline with the frequency scale TUNED to the true mineral (oracle).

For each simulated material, sweep the scale s (default 0.95-1.15, step 0.005). At every s, rank all
minerals by cosine (each mineral = its best reference spectrum). The "tuned" scale is the s that gives
the true mineral its best rank (ties -> highest cosine). This uses the answer, so it is an upper bound
on what the naive baseline can do, not a blind result.

Each row of the slide: original DFT spectrum (dashed grey), scaled spectrum (black), and the
best-matching reference of the true mineral (red), with the scale, rank and cosine.

Usage (on the SCC, from the network repo so data.rruff is importable):
    python tuned_slide.py                       # writes slides_baseline/tuned_scale.png + tuned_scale.csv
    python tuned_slide.py --smin 0.95 --smax 1.15 --sstep 0.005
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import naive_match as nm  # noqa: E402

PRETTY = {"silicon": "Silicon", "diamond": "Diamond", "quartz": "Quartz"}
INK, MUTED, GRID, TRUTH_COL = "#1f2328", "#6e7781", "#d0d7de", "#c2412d"


def mineral_rank(cos_row, mineral, truth):
    """Rank of the true mineral when each mineral is scored by its best reference."""
    best = {}
    for j in np.argsort(-cos_row):
        if mineral[j] not in best:
            best[mineral[j]] = j
    names = list(best)
    for k, m in enumerate(names, 1):
        if truth[best[m]]:
            return k, best[m], names[0], len(names)
    return None, None, names[0], len(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="append", default=None, help="name:spectrum.csv (repeatable)")
    ap.add_argument("--model", default="excellent_unoriented")
    ap.add_argument("--cache", default=nm.DEFAULT_CACHE)
    ap.add_argument("--refs", default=None)
    ap.add_argument("--repo", default=nm.DEFAULT_REPO)
    ap.add_argument("--smin", type=float, default=0.95)
    ap.add_argument("--smax", type=float, default=1.15)
    ap.add_argument("--sstep", type=float, default=0.005)
    ap.add_argument("--outdir", default=os.path.join(HERE, "slides_baseline"))
    a = ap.parse_args()

    refs_path = a.refs
    if refs_path is None:
        hits = sorted(glob.glob(os.path.join(a.cache, a.model, "version_*", "refs.npz")))
        if len(hits) != 1:
            sys.exit("expected one refs.npz under %s/%s/version_*/, found %s" % (a.cache, a.model, hits))
        refs_path = hits[0]
    refs = np.load(refs_path)
    R = refs["tr_spectrum"].astype(np.float64)
    mineral = refs["tr_mineral"].astype(str)
    fname = refs["tr_filename"].astype(str)
    grid = refs["wavenumber"]
    interp, norm, prep_src = nm.get_prep(a.repo)
    scales = np.round(np.arange(a.smin, a.smax + a.sstep / 2, a.sstep), 4)
    print("references: %d spectra, %d minerals | prep: %s | scales %g-%g step %g"
          % (len(R), len(np.unique(mineral)), prep_src, scales[0], scales[-1], a.sstep))

    rows = []
    for item in (a.sim or nm.DEFAULT_SIMS):
        name, path = item.split(":", 1)
        spec = np.loadtxt(path, delimiter=",", skiprows=1)
        spec = spec[np.argsort(spec[:, 0])]
        truth = np.char.lower(mineral) == name.lower()
        if not truth.any():
            truth = np.array([name.lower() in m.lower() for m in mineral])
        if not truth.any():
            print("!! %s: true mineral not in reference set, skipped" % name)
            continue
        X = np.empty((len(scales), len(grid)))
        for i, s in enumerate(scales):
            sp = spec.copy()
            sp[:, 0] *= s
            X[i] = norm(interp(sp, grid))
        cos = nm.cosine_rows(X, R)
        i1 = int(np.argmin(np.abs(scales - 1.0)))
        best = None
        for i in range(len(scales)):
            rk, j, top1, n_min = mineral_rank(cos[i], mineral, truth)
            key = (rk, -cos[i, j])
            if best is None or key < best[0]:
                best = (key, i, rk, j, top1, n_min)
        _, i, rk, j, top1, n_min = best
        rk1, _, _, _ = mineral_rank(cos[i1], mineral, truth)
        peak = spec[np.argmax(spec[:, 1]), 0]
        print("%-8s tuned x%g: rank %d / %d (was %d at x1.00), cos %.3f vs %s %s; top-1 at that scale %s"
              % (name, scales[i], rk, n_min, rk1, cos[i, j], mineral[j], nm.short_id(fname[j]), top1))
        rows.append(dict(name=name, s=scales[i], rank=rk, rank1=rk1, n=n_min, cos=cos[i, j], j=j,
                         x0=X[i1], xs=X[i], peak=peak, top1=top1))

    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "tuned_scale.csv"), "w") as f:
        f.write("material,tuned_scale,mineral_rank,rank_at_x1,n_minerals,cos,ref,top1_at_tuned\n")
        for r in rows:
            f.write("%s,%g,%d,%d,%d,%.4f,%s,%s\n" % (r["name"], r["s"], r["rank"], r["rank1"], r["n"], r["cos"],
                                                     nm.short_id(fname[r["j"]]).split(",")[0], r["top1"]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED})
    fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
    gs = fig.add_gridspec(len(rows), 1, left=0.25, right=0.97, top=0.84, bottom=0.12, hspace=0.22)
    fig.text(0.03, 0.945, "Tuning the frequency scale to the mineral", fontsize=22, weight="bold",
             va="center")
    n_top = sum(r["rank"] == 1 for r in rows)
    sub = ("Cosine baseline at the scale that best fits the true mineral: %d of %d rank #1"
           % (n_top, len(rows)))
    fig.text(0.03, 0.895, sub, fontsize=14, color=MUTED, va="center")
    axes = []
    for k, r in enumerate(rows):
        ax = fig.add_subplot(gs[k])
        axes.append(ax)
        ref = R[r["j"]] / max(R[r["j"]].max(), 1e-12)
        ax.plot(grid, r["x0"], color="#8c959f", lw=1.0, ls=(0, (3, 2)))
        ax.plot(grid, ref, color=TRUTH_COL, lw=2.4, alpha=0.85)
        ax.plot(grid, r["xs"], color=INK, lw=1.2)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, 1.12)
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="x", labelbottom=False, length=0)
        pos = ax.get_position()
        ym = pos.y0 + pos.height / 2
        fig.text(0.03, ym + 0.045, PRETTY.get(r["name"], r["name"]), fontsize=17, weight="bold", va="center")
        fig.text(0.03, ym + 0.003, "scale ×%.3f  (peak %.0f → %.0f cm⁻¹)"
                 % (r["s"], r["peak"], r["peak"] * r["s"]), fontsize=11.5, color=INK, va="center")
        fig.text(0.03, ym - 0.035, "rank #%d of %d  (was #%d)   cos %.3f"
                 % (r["rank"], r["n"], r["rank1"], r["cos"]), fontsize=11.5,
                 color=TRUTH_COL if r["rank"] == 1 else MUTED, weight="bold", va="center")
    axes[-1].tick_params(axis="x", labelbottom=True, labelsize=11)
    axes[-1].set_xlabel("Raman shift (cm⁻¹)", fontsize=12)
    fig.text(0.97, 0.025, "dashed grey = DFT as computed   |   black = DFT scaled   |   red = RRUFF reference of the true mineral",
             fontsize=10, color=MUTED, ha="right")
    out = os.path.join(a.outdir, "tuned_scale.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
