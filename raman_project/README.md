# Raman project: simulated spectra vs. a contrastive Raman-matching network

**Question:** can a Raman spectrum simulated from the crystal structure alone (DFT, no experimental
input) be identified by a contrastive spectrum-matching network trained on experimental RRUFF data?

- Network: Li, Schmidt & Alstrom, *Raman spectrum matching with contrastive representation learning*,
  Analyst 147 (2022) 2238. Upstream code and trained weights are used unmodified
  (`lyn1874/raman_spectra_matching_with_contrastive_learning`).
- Test materials: **silicon**, **diamond**, **quartz** (all in the RRUFF reference library).
- Main model: `excellent_unoriented` (3554 RRUFF reference spectra, 1310 minerals, 76–1403 cm⁻¹ grid,
  6 independently trained "repeats").

Full step-by-step notes, with SCC paths and environment, are in [`pipeline.txt`](pipeline.txt).

## Pipeline

| Stage | What | Script(s) |
|---|---|---|
| 1. Simulate | VASP (PBE): relax → Γ-point phonons (DFPT) → dielectric tensor at ±0.01 Å along each optical mode → Lorentzian-broadened spectrum (0–1600 cm⁻¹, 0.5 cm⁻¹ step) | `<material>_test/run_pipeline.sh`, `raman.py` |
| 2. Convert | Interpolate onto the model's wavenumber grid and min-max normalize, using the network repo's own functions; optional frequency `--scale` | `to_model_input.py` |
| 3a. Cache | Encode all RRUFF references once per model and repeat | `build_cache.py`, `build_cache.qsub` |
| 3b. Score | Score inputs against every cached reference with every repeat; no aggregation | `score.py` |
| 3c. Rank | Ensemble/per-repeat, per-mineral/per-spectrum rankings from a score file | `postprocess.py` |
| Scale scan | Sweep the frequency scale ×1.000–1.100 (step 0.005) for Si, diamond and quartz | `scan_network.qsub` → `scan_summary.py` |
| Baseline | Cosine similarity + the same scale sweep, no network | `naive_match.py` |

`match_sim.py` is the older, slower all-in-one version of Stage 3 (kept as a reference implementation).
`rmatch_common.py` holds shared helpers (repo/cache paths, model grids, architecture params).

> **Grid gotcha:** upstream `const.give_args_test()` sets `max_wave=1024` for `excellent_unoriented`,
> but the trained models use 76–1403 cm⁻¹ (1328 points). The scripts here set the grids explicitly:
> `raw` = 40–1495 cm⁻¹ (1456 pts), `excellent_unoriented` = 76–1403 cm⁻¹ (1328 pts).

## Folder contents

### DFT simulations
| Folder | Contents |
|---|---|
| `si_test/` | VASP inputs (`POSCAR`, `INCAR.relax/.phonon/.eps`, `KPOINTS`), `run_pipeline.sh`, and `results/si_raman_{modes,spectrum}.csv`. Si: 3 degenerate modes at 502.45 cm⁻¹ (expt. 520.7). |
| `diamond_test/` | Same layout as `si_test/`, plus `POTCAR`, the run log, zipped stage outputs (`01_relax.zip`, `02_phonon.zip`, `03_raman.zip`) and `results/diamond_raman_{modes,spectrum}.csv`. Main mode at ~1295 cm⁻¹. |
| `quartz_test/` | Groupmate's quartz run (24 optical modes, 48 dielectric runs): log, plot, `results/quartz_raman_{modes,spectrum}.csv`, and model-input CSVs at ×1.0, ×1.036 and ×1.075. Main peak at 432 cm⁻¹ (expt. ~464). |
| `Quartz.zip`, `diamond_test.zip` | Original archives of the quartz and diamond runs as received. |

The READMEs inside `diamond_test/` and `quartz_test/` are copies of the Si one and still describe Si.

### Code
| File | Purpose |
|---|---|
| `raman.py` | `displace` / `collect` subcommands: build displaced structures from the phonon OUTCAR; collect dielectric tensors into Raman activities and a broadened spectrum (needs only numpy). |
| `to_model_input.py` | Stage 2 conversion to a model's input grid. |
| `build_cache.py`, `build_cache.qsub` | Stage 3a reference-feature cache (SCC job). |
| `score.py` | Stage 3b scoring → `.npz` with `scores[repeat, input, reference]`. |
| `postprocess.py` | Stage 3c rankings / CSV tables from a score file. |
| `match_sim.py` | All-in-one Stage 3 (slow reference implementation). |
| `scan_network.qsub` | Network scale sweep for all three materials (SCC job, writes to `scan_net/` on the SCC). |
| `scan_summary.py` | Blind ranking from the sweep: each mineral keeps its best score over all scales. |
| `naive_match.py` | Cosine-similarity baseline with the same sweep. |
| `plot_matches.py` | Input spectrum vs. its top-k matching references (several layouts). |
| `plot_repeat_sweep.py` | One repeat, all three materials, at each one's best-scoring scale. |
| `plot_scale_top.py` | One material at one fixed scale with its top-k reference spectra. |
| `rmatch_common.py` | Shared helpers. |

### Results and notes
| File | Contents |
|---|---|
| `results_si_2026-11-16.txt` | First Si results: experimental Si controls and the ×1.036-scaled simulation rank Si #1 in all 6 repeats; the unscaled simulation does not (Diamond wins). |
| `scan_notes.txt` | Quartz scale scan (2026-11-30): rank 548 at ×1.0 → rank 1 at ×1.075; blind max-over-scales puts quartz essentially tied with Claudetite. Takeaways and next experiments. |
| `pipeline.txt` | Detailed pipeline, SCC paths, environment, open concerns. |
| `Raman matching - Si diamond quartz vs RRUFF.pdf` | Write-up of the Si / diamond / quartz comparison. |

### Figures
| File(s) | Shows |
|---|---|
| `all_models_spec10.png`, `all_models_diamond_spec10.png`, `all_models_quartz_spec10.png` | Top-10 reference spectra for each of the 6 models. |
| `quartz_scan_repeat2.png`, `diamond_scan_repeat1.png` | Coarse scale scans for a single repeat. |
| `repeat1_sweep.png`, `all_repeats.png` | Blind network sweep results (one repeat / all repeats). |
| `quartz_x1075_top10.png` | Quartz at ×1.075 with its top-10 matches. |
| `sim_stack.png`, `sim_overlay.png`, `sim_repeats.png` | Simulated spectra stacked / overlaid with matches / per-repeat top matches. |
| `naive_*.png` (top level) | Cosine-baseline match plots for Si, diamond, quartz. |
| `naive_scan_100_110/`, `naive_scan_100_110_s0005/`, `naive_scan_100_120/` | Cosine-baseline runs over scale ranges ×1.00–1.10 (default step, and step 0.005) and ×1.00–1.20: plots, `naive_<material>_top.csv`, and the full `naive_scores.npz`. |

## Where things run

Stages 2–3 run on BU's SCC (`module load miniconda && conda activate raman`) and need the network repo
and cache under `/projectnb/me500jc/students/dgordon/raman_matching/`. Large outputs (the reference
cache and `scan_net/` score files) live there, not in this folder.

## Key findings

- Matching is dominated by **main-peak position**. PBE frequencies run soft (Si ~3.6%, quartz ~7%),
  and that error alone moves the true mineral from rank 1 to rank ~550 (quartz).
- After a blind frequency-scale sweep (each mineral keeps its best score over ×1.000–1.100), simulated
  Si, diamond and quartz each come back as rank 1 of 1310 minerals.
- Scores are raw similarity logits: not probabilities and not comparable across materials.
- When the input is off-distribution, the 6 repeats disagree; that disagreement may be a useful
  "don't trust this match" signal.

## Figures

**1. DFT simulation.** Raman spectrum of α-quartz computed from the crystal structure alone (VASP, PBE).
Dotted lines mark the Raman-active phonon modes.

![Simulated quartz Raman spectrum](figures/1_dft_quartz_spectrum.png)

**2. The frequency problem.** Simulated Si as computed (bottom) peaks ~18 cm⁻¹ low, and the network ranks
Diamond above Silicon. Scaling the frequencies by ×1.036 to correct PBE softening (top) makes Silicon
the clear #1 match.

![Simulated Si, scaled vs unscaled, top-5 matches](figures/2_si_scaled_vs_unscaled.png)

**3. Blind scale sweep.** Each simulated spectrum (blue) at the scale where it matched best, over the
best-matching RRUFF spectrum (orange). All three materials are identified at rank 1 of 1310 minerals.

![Blind sweep: Si, diamond, quartz](figures/3_blind_sweep_si_diamond_quartz.png)

**4. Quartz matches.** At ×1.075, all top-10 RRUFF reference spectra returned by the 6-model ensemble
are quartz.

![Quartz top-10 matches](figures/4_quartz_top10_matches.png)
