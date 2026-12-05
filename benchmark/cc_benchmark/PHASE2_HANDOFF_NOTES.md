# Phase 2 Handoff Notes (PR #19 → Phase 2 / `cf753ff4`)

> **Context:** `fir` interference check `8645355` proved that at 4 cores and 48 fits/node (`submit_realeeg_cpu_unified.sh`), `jamica` JAX CPU slows down `2.69×` vs alone (NumPy `1.11×`, Picard `1.42×`, Infomax `1.37×`). Therefore:
> - All 48/node real-EEG CPU runs stamp `timing_valid=false` (`timing_invalid_reason="48 fits per node; 8645355"`).
> - Quality aggregators keep `timing_valid=false` rows for quality metrics (MIR, remnant pairwise dependence, near-dipolarity, convergence, iteration counts, stop reasons) while **nulling out** every fit-time / wall-time / per-iteration-time column (`NaN`/`None`).
> - Timing aggregators **drop** `timing_valid=false` records.
> - Valid CPU timing comes **exclusively** from:
>   1. `fixed_workload` (`itercurve` / `itercurve_extra`: 8/node NUMA-isolated for Python + MNE ICA, Fortran sequentially ALONE),
>   2. `realeeg_cpu_timed` (`submit_realeeg_cpu_timed.sh`: 5 stratified `ds004505` recordings `sub-01, sub-02, sub-04, sub-09, sub-19` × 6 methods, `T=4`, 8/node NUMA-isolated, `timing_valid=true`), and
>   3. the block-size / 65k-iter sweeps (`sweep/submit_*`, `timing_valid=true`).

---

## 1. Paper Figure / Table Scripts Reading Real-EEG CPU Fit Times (ACTION REQUIRED IN PHASE 2)

**Rule:** Each of the 4 scripts below currently reads real-EEG CPU `fit_runtime_s` from `benchmark_results.csv`. In Phase 2, **each MUST be updated to read CPU times ONLY from `fixed_workload` (`itercurve` / `itercurve_extra`) or `realeeg_cpu_timed` (or `benchmark_timing_results.csv`), OR be deleted.**

1. **`scripts/paper/figures/make_main_figures.py`** (loads `BENCH_505 = V030 / "agg/ds004505/benchmark_results.csv"` at **L66**):
   - **`_figure4_integrity_stats()` — L2025–L2062:** expects all 6 methods (`AMICA-Python (JAX-GPU)`, `Picard`, `Infomax`, `FastICA`, `AMICA-Python (JAX-CPU)`, `AMICA-Python (NumPy-CPU)` at **L2025–L2031**), rejects `NaN` in `bench.fit_runtime_s` (**L2042**), and computes `rows.fit_runtime_s.quantile([0.25, 0.5, 0.75])` (**L2050**).
   - **`_make_figure4_runtime_legacy()` — L2334–L2360:** reads and plots `bench.loc[bench.method == method, "fit_runtime_s"]` (**L2335–L2337**) for all real-EEG CPU methods.
   - **`make_figure4()` (Main Figure 4A) — L3144–L3176:** `methods_a = ["AMICA-Python (JAX-GPU)", "Picard", "Infomax", "FastICA"]` (**L3144**) reads `bench.loc[bench.method == method, "fit_runtime_s"]` (**L3146**) for real-EEG CPU Picard, Infomax, and FastICA.
2. **`benchmark/zenodo_figures/render_fig_runtime_combined.py`**:
   - **L38, L44, L53–L55, L134:** reads `fit_runtime_s` from `benchmark_results.csv` across all methods (including real-EEG CPU Picard, Infomax, FastICA, JAX-CPU, NumPy-CPU). Must switch CPU timing source to `fixed_workload` / `realeeg_cpu_timed` or be deleted.
3. **`benchmark/zenodo_figures/render_fig4_performance.py`**:
   - **L29, L59, L80:** reads `g.fit_runtime_s` from `benchmark_results.csv` for quality-vs-cost trade-off and runtime panels across real-EEG CPU methods. Must switch CPU timing source to `fixed_workload` / `realeeg_cpu_timed` or be deleted.
4. **`amica_python/benchmark/viz/paper_figures.py`**:
   - **L143, L188, L806, L981–L982:** requires/aggregates `fit_runtime_s` from `bench_df` (`benchmark_results.csv`).
   - **`plot_runtime_summary()` — L1151–L1248** (specifically **L1160–L1172, L1239**, called at **L1852**): plots `fit_runtime_s` from `bench_df` and writes `fig05_runtime_stats.csv`.
   - **L1975–L2006:** backend comparison plot reading `fit_runtime_s` from `bench_df`. Must filter to `timing_valid=true` / read from `fixed_workload` or `realeeg_cpu_timed`, or be removed from paper figure generation.

*(Verified clean — quality/stopping/fixed-workload only: `benchmark/zenodo_figures/compute_estimates.py`, `scripts/paper/figures/make_tab_stopping_status.py`, `benchmark/zenodo_figures/render_fig3_realeeg.py`, `benchmark/zenodo_figures/render_fig_mir_combined.py`, `benchmark/zenodo_figures/render_cluster_figures.py`, `scripts/paper/figures/make_tab_cross_implementation.py`.)*

---

## 2. Phase 2 Delete / Cleanup List
- **`scripts/paper/figures/make_tab_cross_recording.py`** — **lines 1–184 (entire file)** (Table S5, superseded by `itercurve_extra` at 1,000 iters).
- **`benchmark/cc_benchmark/env.template`** — **line 73** (`export CROSSREC_RESULTS_DIR=...`) and **line 79** (`cross-recording` comment).
- **`benchmark/cc_benchmark/submit_cross_recording_cpu.sh`** & **`submit_cross_recording_gpu.sh`** — marked REMOVED FROM CAMPAIGN (Table S5 deleted).
- **`benchmark/cc_benchmark/submit_scaling_cpu.sh`** & **`submit_scaling_gpu.sh`** — marked REMOVED FROM CAMPAIGN (Fig S2 deleted).
- **Pin repinning in Phase 2:** repin `jamica` from provisional `ac8bbc3` to final **`0820572`** before submitting any campaign jobs.
