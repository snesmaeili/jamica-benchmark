# Paper Figures & Tables (`scripts/paper/figures/`)

All figure and LaTeX table producers operate strictly on completed benchmark results outside the repository (`<results-root>/results/<study>/aggregated/`) and perform no model fitting. Every figure script uses the shared `style.py` module (87/180 mm geometry, 2.85 in panels, 400 dpi, white background, no top/right spines, tick size 0, explicit 8-implementation palette with precision-encoded line styles and backend-encoded markers) and saves both vector PDF and 400-dpi PNG.

## Usage

```bash
export JAMICA_BENCH_RESULTS=/path/to/jamica_paper_results
export JAMICA_BENCH_OUT=/path/to/paper_assets

python scripts/paper/figures/make_main_figures.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python scripts/paper/figures/plot_chunk_sweep.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python benchmark/comparator/plot_iter_curve.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python scripts/paper/figures/make_mixed_precision_comparison.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python scripts/paper/figures/compute_estimates.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python scripts/paper/figures/emit_table_mir.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
```

Every `make_tab_*.py` script (including `make_tab_node_sharing.py` and `make_tab_package_settings.py`) accepts `--results-root` and `--out`.

## Timing Sources

- **Figure 4A (real-EEG deployment runtime):** GPU times from `results/realeeg/aggregated/` (`timing_valid=true`); real-EEG CPU times exclusively from `results/realeeg_cpu_timed/aggregated/benchmark_timing_results.csv` (`timing_valid=true`).
- **Figure 4B & Table S4 (cross-implementation speed):** exclusively from `results/fixed_workload/aggregated/` and `results/iter_curve/aggregated/`.
- **Block & iteration sweeps:** from `results/sweep_cpu/aggregated/` and `results/sweep_gpu/aggregated/` (selected medians with unselected `r1` Q25–Q75 bands; `amica_python_numpy` at `65,536` dropped).
