#!/usr/bin/env python3
"""Slide figures for the naive cosine baseline at x1.00 (no frequency scaling, no network).

One 16:9 PNG per simulated material:
    simulated spectrum on top -> top-5 RRUFF reference spectra by cosine similarity
    -> "..." -> the true mineral and the rank where it landed.
Default --level mineral: each mineral is ranked by its best-matching reference spectrum (top 5 =
5 different minerals). --level reference ranks individual spectra instead.
If the true mineral is already in the top 5 (diamond), the ellipsis row is skipped.

Reuses naive_match.py (same folder) for the references, interpolation and normalization, so the
numbers match the baseline sweep at its x1.00 column.

Usage (on the SCC):
    module unload python3; module load miniconda && conda activate raman
    python baseline_slides.py                     # Si, diamond, quartz; writes slides_baseline/
    python baseline_slides.py --scale 1.0 --topk 5 --outdir slides_baseline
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
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
REF_COL, TRUTH_COL, SIM_COL = "#2f6db5", "#c2412d", "#1f2328"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="append", default=None, help="name:spectrum.csv (repeatable)")
    ap.add_argument("--model", default="excellent_unoriented")
    ap.add_argument("--cache", default=nm.DEFAULT_CACHE)
    ap.add_argument("--refs", default=None)
    ap.add_argument("--repo", default=nm.DEFAULT_REPO)
    ap.add_argument("--scale", type=float, default=1.0, help="single frequency scale (baseline = 1.0)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--level", choices=["mineral", "reference"], default="mineral",
                    help="rank minerals (each by its best reference spectrum) or individual reference spectra")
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
    n_ref, n_min = len(R), len(np.unique(mineral))
    print("references: %d spectra, %d minerals | prep: %s" % (n_ref, n_min, prep_src))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})

    os.makedirs(a.outdir, exist_ok=True)
    summary = []
    for item in (a.sim or nm.DEFAULT_SIMS):
        name, path = item.split(":", 1)
        spec = np.loadtxt(path, delimiter=",", skiprows=1)
        spec = spec[np.argsort(spec[:, 0])]
        sp = spec.copy()
        sp[:, 0] *= a.scale
        x = norm(interp(sp, grid))
        cos = nm.cosine_rows(x[None, :], R)[0]
        order = np.argsort(-cos)

        truth = np.char.lower(mineral) == name.lower()
        if not truth.any():
            truth = np.array([name.lower() in m.lower() for m in mineral])
        if not truth.any():
            print("!! %s: true mineral not in reference set, skipped" % name)
            continue
        ref_rank = int(np.where(truth[order])[0][0]) + 1       # first true-mineral reference
        seen, min_rank = [], None
        for j in order:                                          # mineral-level rank
            if mineral[j] not in seen:
                seen.append(mineral[j])
                if truth[j]:
                    min_rank = len(seen)
                    break
        if a.level == "mineral":                                 # best reference per mineral, in rank order
            seen_m, use = set(), []
            for j in order:
                if mineral[j] not in seen_m:
                    seen_m.add(mineral[j])
                    use.append(j)
            use, show_rank, n_tot, unit = np.array(use), min_rank, n_min, "minerals"
        else:
            use, show_rank, n_tot, unit = order, ref_rank, n_ref, "spectra"
        j_truth = use[show_rank - 1]
        print("%-8s x%g: first %s at reference rank %d / %d (mineral rank %d / %d), cos %.3f; top-1 %s %.3f"
              % (name, a.scale, mineral[j_truth], ref_rank, n_ref, min_rank, n_min, cos[j_truth],
                 mineral[order[0]], cos[order[0]]))
        summary.append((name, ref_rank, min_rank, cos[j_truth], mineral[order[0]], cos[order[0]]))

        # rows: sim, top-k, [ellipsis, truth]
        rows = [("sim", None)] + [("ref", (k + 1, use[k])) for k in range(a.topk)]
        if show_rank > a.topk:
            rows += [("gap", None), ("ref", (show_rank, j_truth))]
        hr = [0.45 if r[0] == "gap" else 1.0 for r in rows]
        fig = plt.figure(figsize=(13.333, 7.5), dpi=200)
        gs = fig.add_gridspec(len(rows), 1, height_ratios=hr, left=0.25, right=0.97,
                              top=0.86, bottom=0.10, hspace=0.18)
        title = "Cosine baseline: simulated %s vs. %d RRUFF %s" % (PRETTY.get(name, name), n_tot, unit)
        fig.text(0.03, 0.945, title, fontsize=22, weight="bold", va="center")
        sub = "No frequency scaling. %s lands at rank %d of %d %s." % (
            PRETTY.get(name, name), show_rank, n_tot, unit)
        fig.text(0.03, 0.895, sub, fontsize=14, color=MUTED, va="center")

        axes = []
        for i, (kind, info) in enumerate(rows):
            ax = fig.add_subplot(gs[i])
            axes.append(ax)
            ax.set_xlim(grid[0], grid[-1])
            ax.set_yticks([])
            for s in ("left", "right", "top"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(axis="x", labelbottom=False, length=0)
            if kind == "gap":
                ax.axis("off")
                ax.text(0.5, 0.5, "⋮", transform=ax.transAxes, ha="center", va="center",
                        fontsize=26, color=MUTED)
                fig.text(0.03, ax.get_position().y0 + ax.get_position().height / 2,
                         "ranks %d–%d" % (a.topk + 1, show_rank - 1), fontsize=12, color=MUTED,
                         va="center")
                continue
            ymid = ax.get_position().y0 + ax.get_position().height / 2
            if kind == "sim":
                ax.fill_between(grid, x, color=SIM_COL, alpha=0.08, lw=0)
                ax.plot(grid, x, color=SIM_COL, lw=1.6)
                ax.set_ylim(0, 1.12)
                fig.text(0.03, ymid + 0.012, "Simulated %s" % PRETTY.get(name, name), fontsize=14,
                         weight="bold", va="center")
                fig.text(0.03, ymid - 0.022, "DFT, peak %.0f cm⁻¹" % spec[np.argmax(spec[:, 1]), 0],
                         fontsize=11, color=MUTED, va="center")
                continue
            rank, j = info
            col = TRUTH_COL if truth[j] else REF_COL
            ref = R[j] / max(R[j].max(), 1e-12)
            ax.plot(grid, x, color="#8c959f", lw=0.9, ls=(0, (3, 2)))
            ax.plot(grid, ref, color=col, lw=1.4)
            ax.set_ylim(0, 1.12)
            fig.text(0.03, ymid + 0.012, "#%d  %s" % (rank, mineral[j]), fontsize=14, weight="bold",
                     color=col, va="center")
            fig.text(0.03, ymid - 0.022, "cos %.3f   %s" % (cos[j], nm.short_id(fname[j])), fontsize=11,
                     color=MUTED, va="center")
        axes[-1].tick_params(axis="x", labelbottom=True, labelsize=11)
        axes[-1].set_xlabel("Raman shift (cm⁻¹)", fontsize=12)
        fig.text(0.97, 0.025, "dashed grey = simulated spectrum overlaid   |   red = true mineral",
                 fontsize=10, color=MUTED, ha="right")
        out = os.path.join(a.outdir, "baseline_%s.png" % name)
        fig.savefig(out, dpi=200, facecolor="white")
        plt.close(fig)
        print("    wrote %s" % out)

    with open(os.path.join(a.outdir, "baseline_ranks.csv"), "w") as f:
        f.write("material,scale,first_truth_ref_rank,n_refs,truth_mineral_rank,n_minerals,truth_cos,top1,top1_cos\n")
        for name, rr, mr, tc, t1, c1 in summary:
            f.write("%s,%g,%d,%d,%d,%d,%.4f,%s,%.4f\n" % (name, a.scale, rr, n_ref, mr, n_min, tc, t1, c1))


if __name__ == "__main__":
    main()
