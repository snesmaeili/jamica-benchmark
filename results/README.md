# Results directory

This directory holds committed preprint-only aggregated inputs and serves as the
default output location for local benchmark runs. Large binary artifacts
(`.pkl`, `.fdt`, `.npy`, `.npz`, `.mat`) and generated manuscript assets
(`results/paper_assets/`) are `.gitignore`d.

Historical exploratory outputs and pre-v0.3.0 run dumps are preserved at git
tag `preprint-v1` (`c3e9dc9`).

## Committed preprint inputs

```
results/
├── ds004504_v3_50hz/     # Preprint component_metrics.csv (ds004504)
├── ds004621_v3_50hz/     # Preprint component_metrics.csv (ds004621)
├── mem_compare/          # Cross-implementation peak memory table & sub-01 JSONs
├── mem_multisubj/        # Multi-subject CPU peak RSS JSONs (sub-02..06)
├── mne_chunking/         # Frozen chunking parity summary.json
├── rt_gpu_100/           # 100-iter GPU comparator JSONs (read by build_mem_table.py)
└── scaling/              # CPU/GPU runtime & memory scaling JSONs
```

## Regenerating results and manuscript assets

- **Cluster campaigns:** see `benchmark/cc_benchmark/README.md` and `REPRODUCING.md`
- **Cross-implementation comparator:** see `BENCHMARKING.md` and `benchmark/comparator/implementation_perf.py`
- **Manuscript figures and tables:** see `scripts/paper/figures/README.md` and `benchmark/zenodo_figures/README.md`
