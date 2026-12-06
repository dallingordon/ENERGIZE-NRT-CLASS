#!/usr/bin/env python3
"""Naive baseline: cosine similarity + multiplicative frequency sweep, no network.

For each simulated spectrum and each scale s in the sweep:
    multiply wavenumbers by s -> interpolate onto the model grid (76-1403 cm-1 for excellent_unoriented)
    -> min-max normalize -> cosine similarity against every reference spectrum in the cached RRUFF set.
Then for every reference spectrum keep its MAX cosine over the sweep (and the scale that gave it),
rank, and plot the top-k individual reference spectra per material.

Blind: no knowledge of the right scale is used. Anything pushed past the grid edge is simply truncated
(interpolation fills 0 outside the data range), same as the network pipeline. Cosine is invariant to
overall intensity, so min-max normalization only matters through the min shift.

Uses the repo's own interpolation/normalization (data.rruff.find_interp / norm) when importable, so the
inputs are treated exactly like the references; otherwise falls back to an equivalent numpy version.

Usage (on the SCC, any directory; only needs numpy + matplotlib):
    python naive_match.py                         # Si, diamond, quartz with the default paths
    python naive_match.py --sim quartz:path/to/quartz_raman_spectrum.csv --topk 15
Outputs in --outdir (default <raman_project>/naive_scan/):
    naive_<name>.png             simulated spectrum on top, top-k reference spectra below
                                 (true mineral in red, sim at that ref's best scale overlaid in grey)
    naive_<name>_top.csv         top-k references with cosine, best scale, rank
    naive_scores.npz             full cos[scale, ref] matrix per material, for re-analysis
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = ("/projectnb/me500jc/students/dgordon/raman_matching/"
                "raman_spectra_matching_with_contrastive_learning")
DEFAULT_CACHE = "/projectnb/me500jc/students/dgordon/raman_matching/cache"
DEFAULT_SIMS = [
    "silicon:" + os.path.join(HERE, "si_test/results/si_raman_spectrum.csv"),
    "diamond:" + os.path.join(HERE, "diamond_test/results/diamond_raman_spectrum.csv"),
    "quartz:" + os.path.join(HERE, "quartz_test/results/quartz_raman_spectrum.csv"),
]


# ----------------------------------------------------------------------------- interpolation / norm
def get_prep(repo):
    """Return (interp(spec[N,2], grid) -> y, norm(y) -> y, source string)."""
    try:
        sys.path.insert(0, repo)
        import data.rruff as rruff  # noqa: E402
        return (lambda spec, grid: rruff.find_interp(spec, grid),
                lambda y: rruff.norm(y, "max_1_min_0"), "data.rruff (repo)")
    except Exception as e:  # noqa: BLE001
        def interp(spec, grid):
            # == scipy interp1d(kind="slinear", bounds_error=False, fill_value=0)
            return np.interp(grid, spec[:, 0], spec[:, 1], left=0.0, right=0.0)

        def norm(y):
            y = np.asarray(y, float)
            rng = y.max() - y.min()
            return (y - y.min()) / rng if rng > 0 else np.zeros_like(y)
        return interp, norm, "numpy fallback (could not import data.rruff: %s)" % e


def short_id(fname):
    """'Diamond__R050205__Raman__780__...' -> 'R050205, 780 nm' (also X-prefixed ids)."""
    s = str(fname)
    m = re.search(r"([RX]\d{6}[A-Za-z_]?)", s)
    nm = re.search(r"__(\d{3})__", s)
    if m:
        return "%s%s" % (m.group(1).rstrip("_"), ", %s nm" % nm.group(1) if nm else "")
    return s[:40]


def cosine_rows(X, R):
    """cos[i, j] between rows of X [S, W] and R [N, W]."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Rn = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    return Xn @ Rn.T


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="append", default=None,
                    help="name:spectrum.csv (truth mineral = name). Repeatable. Default: Si, diamond, quartz")
    ap.add_argument("--model", default="excellent_unoriented", help="which cached reference set / grid")
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--refs", default=None, help="explicit path to refs.npz (overrides --cache/--model)")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--smin", type=float, default=0.90)
    ap.add_argument("--smax", type=float, default=1.10)
    ap.add_argument("--sstep", type=float, default=0.02)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--outdir", default=os.path.join(HERE, "naive_scan"))
    a = ap.parse_args()

    # references (same set the network is scored against)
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
    interp, norm, prep_src = get_prep(a.repo)

    scales = np.round(np.arange(a.smin, a.smax + a.sstep / 2, a.sstep), 4)
    sims = a.sim or DEFAULT_SIMS
    os.makedirs(a.outdir, exist_ok=True)
    print("references: %s  (%d spectra, %d minerals, grid %d-%d cm-1)"
          % (refs_path, len(R), len(np.unique(mineral)), grid[0], grid[-1]))
    print("prep: %s" % prep_src)
    print("scales: %s\n" % " ".join("%g" % s for s in scales))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = {"scales": scales, "grid": grid, "refs_path": refs_path}
    for item in sims:
        name, path = item.split(":", 1)
        spec = np.loadtxt(path, delimiter=",", skiprows=1)
        spec = spec[np.argsort(spec[:, 0])]
        peak = spec[np.argmax(spec[:, 1]), 0]

        X = np.empty((len(scales), len(grid)))
        for i, s in enumerate(scales):
            sp = spec.copy()
            sp[:, 0] *= s
            X[i] = norm(interp(sp, grid))
        cos = cosine_rows(X, R)                    # [S, N]
        best = cos.max(axis=0)                     # max over the sweep, per reference
        best_s = scales[cos.argmax(axis=0)]
        order = np.argsort(-best)

        truth_mask = np.char.lower(mineral) == name.lower()
        if not truth_mask.any():
            truth_mask = np.array([name.lower() in m.lower() for m in mineral])
        truth_names = sorted(set(mineral[truth_mask]))
        spec_rank = (int(np.where(truth_mask[order])[0][0]) + 1) if truth_mask.any() else None
        # mineral-level rank: best reference per mineral
        min_best = {}
        for j in order:
            min_best.setdefault(mineral[j], j)
        min_order = list(min_best)
        min_rank = next((k + 1 for k, m in enumerate(min_order) if m in truth_names), None)

        off = [s for s in scales if peak * s > grid[-1] or peak * s < grid[0]]
        print("=== %s  (%s)  main peak %.1f cm-1%s" % (
            name, path, peak, "  | main peak off grid at x%s (truncated)" % ",".join("%g" % s for s in off)
            if off else ""))
        print("    truth %s: best reference rank %s, mineral rank %s (of %d)"
              % ("/".join(truth_names) or "NOT FOUND", spec_rank, min_rank, len(min_order)))
        for k, j in enumerate(order[:a.topk], 1):
            print("    %2d. %-28s %-18s cos %.4f @x%g%s" % (k, mineral[j], short_id(fname[j]), best[j],
                                                       best_s[j], "  <-- truth" if truth_mask[j] else ""))
        print()

        with open(os.path.join(a.outdir, "naive_%s_top.csv" % name), "w") as f:
            f.write("rank,mineral,ref_id,filename,max_cos,best_scale,is_truth\n")
            for k, j in enumerate(order[:a.topk], 1):
                f.write("%d,%s,%s,%s,%.6f,%g,%d\n" % (k, mineral[j], short_id(fname[j]).split(",")[0],
                                                      fname[j], best[j], best_s[j], truth_mask[j]))
        saved["cos_" + name] = cos
        saved["X_" + name] = X

        # plot: sim (x1.00) on top, then top-k references, sim at that ref's best scale overlaid
        n = a.topk + 1
        fig, ax = plt.subplots(figsize=(9, 1.0 + 0.75 * n))
        gap = 1.45
        i1 = int(np.argmin(np.abs(scales - 1.0)))
        ax.plot(grid, X[i1] + gap * (n - 1), color="black", lw=1.4)
        ax.text(grid[-1], gap * (n - 1) + 1.03, "simulated %s (x%g, peak %.0f cm$^{-1}$)  "
                % (name, scales[i1], peak), ha="right", va="bottom", fontsize=8, weight="bold")
        for k, j in enumerate(order[:a.topk], 1):
            y0 = gap * (n - 1 - k)
            col = "tab:red" if truth_mask[j] else "tab:blue"
            si = int(np.where(scales == best_s[j])[0][0])
            ax.plot(grid, X[si] + y0, color="0.6", lw=0.8, ls="--")
            ax.plot(grid, R[j] / max(R[j].max(), 1e-12) + y0, color=col, lw=1.1)
            ax.text(grid[-1], y0 + 1.03, "%d. %s [%s]  cos %.3f @x%g  " % (k, mineral[j], short_id(fname[j]),
                    best[j], best_s[j]), ha="right", va="bottom", fontsize=7.5, color=col)
        ax.set_yticks([])
        ax.set_xlim(grid[0], grid[-1])
        ax.set_xlabel("Raman shift (cm$^{-1}$)")
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.set_title("Naive match (cosine, no network) | %s | scale %g-%g step %g, max over scales\n"
                     "truth %s: reference rank %s, mineral rank %s | grey dashed = sim at that ref's best scale"
                     % (name, scales[0], scales[-1], a.sstep, "/".join(truth_names) or "not found",
                        spec_rank, min_rank), fontsize=8.5)
        fig.tight_layout()
        out = os.path.join(a.outdir, "naive_%s.png" % name)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("    wrote %s" % out)

    np.savez_compressed(os.path.join(a.outdir, "naive_scores.npz"), **saved)
    print("wrote %s" % os.path.join(a.outdir, "naive_scores.npz"))


if __name__ == "__main__":
    main()
