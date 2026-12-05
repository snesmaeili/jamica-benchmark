# Paper Figures & Tables (`scripts/paper/figures/`)

All figure and LaTeX table producers operate strictly on completed benchmark results outside the repository and perform no model fitting.

## Usage

```bash
export JAMICA_BENCH_RESULTS=/path/to/jamica_paper_results
export JAMICA_BENCH_OUT=/path/to/paper_assets

python scripts/paper/figures/make_main_figures.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python scripts/paper/figures/plot_chunk_sweep.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python scripts/paper/figures/compute_estimates.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
python scripts/paper/figures/emit_table_mir.py --results-root "$JAMICA_BENCH_RESULTS" --out "$JAMICA_BENCH_OUT"
```

Every `make_tab_*.py` script accepts the same `--results-root` and `--out` flags.

## Timing Sources

- **Figure 4A (real-EEG deployment runtime):** GPU times from TamIA (`timing_valid=true`); real-EEG CPU times exclusively from `realeeg_cpu_timed/benchmark_timing_results.csv` (`timing_valid=true`).
- **Figure 4B & Table S4 (cross-implementation speed):** exclusively from `fixed_workload` (`itercurve` / `itercurve_extra`).
- **Figures 5, 6 & S5:** from `sweep/` (`submit_chunk_sweep_*`, `submit_iter_sweep_65k_*`, `submit_numpy_sweep_optA_cpu.sh`).
