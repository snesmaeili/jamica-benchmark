.PHONY: help check-env clean

PYTHON ?= python

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

check-env:  ## Verify JAX, jamica, GPU availability
	$(PYTHON) -c "import jamica; print(f'jamica {jamica.__version__} ({jamica.__file__})')"
	$(PYTHON) -c "import jax; print(f'JAX {jax.__version__}, devices: {jax.devices()}')"
	$(PYTHON) -c "import mne; print(f'MNE {mne.__version__}')"

# Campaign submission scripts live under benchmark/cc_benchmark/, benchmark/mne_synthetic/,
# scripts/multimodel/, and slurm/. Preprint figure/table producers live under
# scripts/paper/figures/ and benchmark/zenodo_figures/.

# ── Utilities ───────────────────────────────────────────────

clean:  ## Remove logs and __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf logs/
	@echo "To also clear results: rm -rf results/*"
