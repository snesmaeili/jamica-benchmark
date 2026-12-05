.PHONY: test lint-sh figures tables

test:
	python -m pytest tests/ benchmark/mne_synthetic/tests/ -q

lint-sh:
	@find . -type f \( -name '*.sh' -o -name '*.sbatch' \) -not -path './.git/*' -not -path './.venv*/*' -exec bash -n {} +

figures:
	@test -n "$(JAMICA_BENCH_RESULTS)" || (echo "Set JAMICA_BENCH_RESULTS to your external results root" >&2; exit 1)
	python scripts/paper/figures/make_main_figures.py --results-root "$(JAMICA_BENCH_RESULTS)" --out "$${JAMICA_BENCH_OUT:-$(JAMICA_BENCH_RESULTS)/paper_assets}"
	python scripts/paper/figures/plot_chunk_sweep.py --results-root "$(JAMICA_BENCH_RESULTS)" --out "$${JAMICA_BENCH_OUT:-$(JAMICA_BENCH_RESULTS)/paper_assets}"

tables:
	@test -n "$(JAMICA_BENCH_RESULTS)" || (echo "Set JAMICA_BENCH_RESULTS to your external results root" >&2; exit 1)
	python scripts/paper/figures/compute_estimates.py --results-root "$(JAMICA_BENCH_RESULTS)" --out "$${JAMICA_BENCH_OUT:-$(JAMICA_BENCH_RESULTS)/paper_assets}"
	python scripts/paper/figures/emit_table_mir.py --results-root "$(JAMICA_BENCH_RESULTS)" --out "$${JAMICA_BENCH_OUT:-$(JAMICA_BENCH_RESULTS)/paper_assets}"
