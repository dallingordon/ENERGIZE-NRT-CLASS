#!/usr/bin/env python3
"""Blind network sweep summary: rank of the true mineral when each mineral keeps its BEST score
over all scales (no knowledge of the right scale), per repeat and for the ensemble mean.

Input: score.py .npz files whose input names look like <name>_x<scale>_input.csv (scan_network.qsub).
Files for several materials can be passed together; they are grouped by <name>, which is also the
truth mineral (silicon / diamond / quartz).

Usage:  python scan_summary.py scan_net/scores_*_c*.npz [--topk 5] [--csv scan_net/summary.csv]
Prints, per material:
  - blind rank by mineral (of 1310) and by reference spectrum (of 3554), ensemble + each repeat
  - the scale at which the truth / the winner scored best
  - top-k minerals (blind, ensemble)
  - truth's rank at each individual scale (ensemble), so x1.000 is the no-correction number
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np

PAT = re.compile(r"^(.+?)_x([0-9.]+)_input\.csv$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    groups = defaultdict(lambda: {"S": [], "scales": []})
    cache_dir = None
    for p in a.scores:
        z = np.load(p, allow_pickle=False)
        cd = str(z["cache_dir"])
        if cache_dir is None:
            cache_dir = cd
        elif cd != cache_dir:
            raise SystemExit("files come from different caches: %s vs %s" % (cache_dir, cd))
        for i, n in enumerate(z["input_name"]):
            m = PAT.match(str(n))
            if not m:
                raise SystemExit("can't parse name/scale from input %s in %s" % (n, p))
            groups[m.group(1)]["S"].append(z["scores"][:, i, :])   # [repeat, ref]
            groups[m.group(1)]["scales"].append(float(m.group(2)))
        repeats = [str(r) for r in z["repeats"]]

    refs = np.load(os.path.join(cache_dir, "refs.npz"))
    tr_label, label_name = refs["tr_label"], refs["label_name"]
    tr_file = refs["tr_filename"]
    classes = np.unique(tr_label)
    idx = [np.where(tr_label == c)[0] for c in classes]
    rows = []

    for name, g in sorted(groups.items()):
        order_s = np.argsort(g["scales"])
        scales = np.asarray(g["scales"])[order_s]
        S = np.stack(g["S"], axis=1)[:, order_s, :]               # [repeat, scale, ref]
        runs = [("ensemble", S.mean(axis=0))] + [(r, S[i]) for i, r in enumerate(repeats)]
        t = [c for c in classes if label_name[c].strip().lower() == name.lower()]
        if not t:
            print("\n=== %s: truth mineral not found in library, skipping" % name)
            continue
        truth = t[0]
        tpos = int(np.where(classes == truth)[0][0])

        print("\n=== %s | %d scales %.3f-%.3f | %d repeats" % (name, len(scales), scales[0], scales[-1], len(repeats)))
        for run, sc in runs:                                       # sc [scale, ref]
            per_min = np.stack([sc[:, v].max(axis=1) for v in idx], axis=1)  # [scale, mineral]
            best_min = per_min.max(axis=0)                         # blind: max over scales
            om = np.argsort(-best_min)
            mrank = int(np.where(om == tpos)[0][0]) + 1
            best_ref = sc.max(axis=0)
            orf = np.argsort(-best_ref)
            srank = int(np.where(tr_label[orf] == truth)[0][0]) + 1
            t_scale = scales[per_min[:, tpos].argmax()]
            win = om[0]
            w_scale = scales[per_min[:, win].argmax()]
            print("  %-9s blind rank: mineral %4d / %d, spectrum %4d / %d | truth best %.3f @x%.3f | "
                  "#1 %s %.3f @x%.3f" % (run, mrank, len(classes), srank, len(tr_label),
                                         best_min[tpos], t_scale, label_name[classes[win]], best_min[win], w_scale))
            rows.append([name, run, mrank, srank, "%.4f" % best_min[tpos], "%.3f" % t_scale,
                         label_name[classes[win]], "%.4f" % best_min[win], "%.3f" % w_scale])
            if run == "ensemble":
                ens_min, ens_om = per_min, om
                print("    top-%d (blind, ensemble):" % a.topk)
                for k, j in enumerate(om[:a.topk], 1):
                    print("      %d. %-30s %.3f @x%.3f%s" % (k, label_name[classes[j]], best_min[j],
                          scales[per_min[:, j].argmax()], "  <-- truth" if j == tpos else ""))
                print("    top-%d reference spectra (blind, ensemble, max over scales):" % a.topk)
                for k, j in enumerate(orf[:a.topk], 1):
                    print("      %d. %-22s %-60s %.3f @x%.3f%s" % (k, label_name[tr_label[j]], tr_file[j][:60],
                          best_ref[j], scales[sc[:, j].argmax()], "  <-- truth" if tr_label[j] == truth else ""))
        print("    truth rank at each single scale (ensemble, by mineral):")
        ranks = [int(np.where(np.argsort(-ens_min[i]) == tpos)[0][0]) + 1 for i in range(len(scales))]
        print("      " + "  ".join("x%.3f:%d" % (s, r) for s, r in zip(scales, ranks)))

    if a.csv:
        with open(a.csv, "w") as f:
            f.write("material,run,blind_mineral_rank,blind_spectrum_rank,truth_best_score,truth_best_scale,"
                    "winner,winner_score,winner_scale\n")
            for r in rows:
                f.write(",".join('"%s"' % x if "," in str(x) else str(x) for x in r) + "\n")
        print("\nwrote", a.csv)


if __name__ == "__main__":
    main()
