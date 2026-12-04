# Synthetic Ground-Truth Benchmark Backlog (Review 2 / PR C)

Items uncovered in Study Review 2 that touch files outside PR C's strict file
ownership (`scripts/paper/figures/*`, `benchmark/zenodo_figures/*`,
`REPRODUCING.md`, `amica_python/benchmark/*`, `benchmark/cc_benchmark/fir_env.sh`)
or require post-campaign figure/table regeneration.

---

## `B7-S1` — Manuscript-Blocking Pre-Publication Fixes

- **`R2-03` (`B7-S1`)** — `scripts/paper/figures/make_tab_synthetic_recovery.py:44,100-108`
  - **Issue:** Table `tab:synthetic-recovery` LaTeX caption hardcodes pre-B0.5 buggy MIR numbers (`~109`, `111.9`, `109.0`, `<0.02 kbits/s`) and claims MIR is non-monotone in recovery.
  - **Action:** Remove all hardcoded numeric values from the LaTeX caption (generate any quoted stats directly from loaded data or keep the caption purely methodological) and update it to describe the B0.5 subspace complete-MIR estimator and honest v1 (3 distinct conditions) / v2 (5 distinct conditions, 20 seeds) regime definitions.

---

## `B7` — Campaign Regeneration, Figure Scripts & Documentation Alignment

- **`R2-02` (`B7` — archive regeneration)** — `scripts/paper/figures/fig2_topography_data/*`
  - **Issue:** Committed Main Figure 2C–D archive predates the `w0.copy()` fix (4 fits warm-started from Infomax's mutated weights) and was generated with pre-rename `amica-python 0.1.0`. PR C fixed the producer (`benchmark/mne_synthetic/run_figure2_topography.py` + `submit_figure2_topography.sh`, defaulting to v2 per D7).
  - **Action:** Regenerate `scripts/paper/figures/fig2_topography_data/` on `fir` using pinned `jamica` and v2 (`benchmark_v2.json`), commit the refreshed archive with repo-relative paths, and verify `initial_weights` orthogonality and `device`/`threads` columns.

- **`R2-13` & `R2-14` (`B7` — table tail recovery & statistical reporting)** — `scripts/paper/figures/make_tab_synthetic_recovery.py:40-45,63-71`; `benchmark/zenodo_figures/render_fig2_synthetic.py:113`
  - **Issue:** `make_tab_synthetic_recovery.py` reports only per-seed medians (`r_topo_median`/`r_source_median`), hiding tail failures, and omits paired CIs / multiple-comparison-aware reporting.
  - **Action:** Report tail recovery (`r_topo_min` or `frac_r_topo_gt_0p95`) alongside medians on the 20-seed v2 suite, add paired difference + bootstrap CIs / prespecified primary contrast family for v2, and clearly label supplementary v1 (`n=10`, 3 conditions) as descriptive.

- **`R2-17` (`B7`)** — `scripts/paper/figures/main_figure_stats.json:2-99,610-633,1169-1186,1515`; `scripts/paper/figures/make_main_figures.py:963-1246,4368-4388`; `scripts/paper/figures/fig2_topography_data/analysis_audit.json:2-4`
  - **Issue:** `main_figure_stats.json` is out of sync with `make_main_figures.py::main()`, omits `figure2.known_topography_recovery`, carries dead `figure3.synthetic`, and embeds personal Windows/cluster paths (`D:\amica-validation-workspace\...`, `/scratch/sesma/...`).
  - **Action:** Regenerate `main_figure_stats.json` and `fig2_topography_data/` in the final B7 figure build with repo-relative paths and exact schema alignment to `make_main_figures.py::main()`.

- **`R2-20` (`B7` — figure/table loader part)** — `scripts/paper/figures/make_tab_synthetic_recovery.py:54-59`; `benchmark/zenodo_figures/render_fig2_synthetic.py:66-67`; `benchmark/zenodo_figures/synth_recovery.csv:275-276`
  - **Issue:** Table and Zenodo figure loaders silently `continue` on `Exception` when reading JSONs (499 of 500 rows in `synth_recovery.csv` silently lost `Mixture,full,0909,AMICA@3k`). PR C fixed `aggregate_synthetic.py` and the Slurm submit scripts (`mkdir -p logs`).
  - **Action:** Fail loudly on JSON parse errors or `len(vals) != expected_n_seeds` in `make_tab_synthetic_recovery.py` and `render_fig2_synthetic.py`, and regenerate `synth_recovery.csv` from v2 (and 3-condition supplementary v1).

- **`R2-21` (`B7` — `REPRODUCING.md` & figure-path contract part)** — `REPRODUCING.md:459`; `scripts/paper/figures/README.md:40`; `benchmark/zenodo_figures/render_fig_synthetic_recovery.py:36`
  - **Issue:** `aggregate_synthetic.py` writes `synthetic_results.csv` and `synthetic_ground_truth_long.csv`, while `render_fig_synthetic_recovery.py:36` and `REPRODUCING.md:459` reference non-existent `synthetic_long_all_metrics.csv`; `scripts/paper/figures/README.md:40` lists `figdata/synth/...` while `make_tab_synthetic_recovery.py:29-32` reads `results/v030/agg/synth/...`. PR C fixed the generator-side hardcoded shapes in `run_figure2_topography.py` and `run_topography_trajectory.py`.
  - **Action:** Align CSV filenames (`synthetic_results.csv` / `synthetic_ground_truth_long.csv`) and archive paths across `REPRODUCING.md`, `scripts/paper/figures/README.md`, `make_tab_synthetic_recovery.py`, and `benchmark/zenodo_figures/render_fig_synthetic_recovery.py`.

- **`R2-23` (`B7`)** — `scripts/paper/figures/make_main_figures.py:58,344-349,1266-1580,4360,4369`
  - **Issue:** 315 lines of dead synthetic plotting code (`make_figure3_combined_archive`, `_load_single_model_synthetic`, `_plot_synthetic_conditions`, `FIG3_SYNTHETIC_AUDIT`) still force `main()` to require `*SINGLE_MODEL_SYNTHETIC_ROOTS.values()` even though `main()` never calls them.
  - **Action:** Remove dead `make_figure3_combined_archive` and helpers (or gate behind an explicit CLI flag) and remove unused synthetic archive directories from `main()`'s unconditional `required` list.

- **`R2-25` (`B7` — `REPRODUCING.md` command update)** — `REPRODUCING.md:444-445`
  - **Issue:** PR C dropped `submit_jax_cpu_synthetic.sh` and `submit_numpy_cpu_synthetic.sh` per D8 (saving `522.65` core-h/config = 97.3% of CPU synthetic cost). `REPRODUCING.md:444-445` still lists `sbatch submit_jax_cpu_synthetic.sh` and `sbatch submit_numpy_cpu_synthetic.sh`, and lines 411–454 still point to `benchmark_v1.json`.
  - **Action:** Update `REPRODUCING.md` synthetic section to reference `benchmark_v2.json`, `mkdir -p logs`, and only the 4 kept submit scripts (`submit_{jax_gpu,picard,infomax,fastica}_synthetic.sh`).

---

## `PR E` — Shared `amica_python/benchmark/` Fixes

- **`R2-06` (`PR E` — `amica_python/benchmark/comparators.py` side)** — `amica_python/benchmark/comparators.py:155,194`
  - **Issue:** MNE's `ICA(method='infomax').n_iter_` returns `max_iter` on early convergence, so `comparators.py:194` (`bool(n_iter < int(max_iter))`) mislabels every early-converging Extended Infomax run as `converged_before_cap=False`. PR C fixed `benchmark/mne_synthetic/run_one_synthetic.py` by capturing MNE's logger with `verbose=True` in `fit_params` and parsing `_infomax_stop_from_log`.
  - **Action:** Apply the same MNE logger capture + `_infomax_stop_from_log` parser inside `amica_python/benchmark/comparators.py` (`fit_mne_ica` / `build_metrics`) and pin with a regression test.
