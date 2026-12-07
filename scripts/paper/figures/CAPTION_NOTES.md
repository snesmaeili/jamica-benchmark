# Caption Notes — Text Removed From Figures

Every suptitle, row banner, panel subtitle, in-panel callout/box/annotation,
per-point value label, and axis direction cue removed from the figure scripts
during publication decluttering is recorded below so the manuscript captions
carry every detail without losing information.

| # | Figure | Panel | Exact removed text |
|---|---|---|---|
| 1 | `fig_amica_workflow` | Figure (suptitle) | `AMICA model and optimisation workflow` |
| 2 | `fig_amica_workflow` | A | `Table tennis sub-01; default 1 <= rho <= 2` (`r"Table tennis sub-01; default $1\leq\rho\leq2$"`) |
| 3 | `fig_amica_workflow` | A | `grey: empirical activations   blue: fitted mixture density` |
| 4 | `fig2_reference_agreement` | A | `lower is better` |
| 5 | `fig2_reference_agreement` | B (4 subplots: `alpha`, `mu`, `beta`, `rho`) | `n=18 / r=<corr> / nRMSE/IQR=<nrmse>` (statistics boxes in each of the 4 density scatter subplots) |
| 6 | `fig2_reference_agreement` | C | `one point per planted map` / `diamonds: median; bars: IQR` |
| 7 | `fig2_reference_agreement` | D | `centred and independently scaled for display` |
| 8 | `fig3_realeeg_benchmark` | Figure (top-left banner) | `PRIMARY ENDPOINT — <N>/<N> contrasts positive` (e.g., `PRIMARY ENDPOINT — 147/147 contrasts positive`) |
| 9 | `fig3_realeeg_benchmark` | Figure (top-right banner) | `SECONDARY DESCRIPTIVE OUTCOMES` |
| 10 | `fig3_realeeg_benchmark` | B, C, D | Repeated per-panel dataset headers `Table tennis / n=...`, `Eyes-closed rest / n=...`, `Eyes-open rest / n=...` (now shown once per row group in Panel A only) |
| 11 | `fig3_realeeg_benchmark` | C (x-axis 3rd line) | `negative favours jamica` |
| 12 | `fig3_realeeg_benchmark` | D (x-axis 3rd line) | `positive favours jamica` |
| 13 | `fig4_runtime_memory` | Figure (suptitle) | `Computational performance and memory-bounded fitting` |
| 14 | `fig4_runtime_memory` | A (subtitle) | `H100 jamica vs CPU solvers` (originally `H100 jamica vs CPU solvers; stopping rules differ`) |
| 15 | `fig4_runtime_memory` | A (per-point annotations) | Per-method median runtime callouts (`f"{median:,.0f}"` next to each median marker) |
| 16 | `fig4_runtime_memory` | B (subtitle) | `sub-01; 64 x 785,328; 100 iterations; one run` |
| 17 | `fig4_runtime_memory` | B (per-point annotations) | Per-implementation fixed-workload runtime callouts (`f"{value:,.1f}"` next to each marker) |
| 18 | `fig4_runtime_memory` | B | `lower is faster` |
| 19 | `fig4_runtime_memory` | C (subtitle) | `six paired recordings; 64 PCs; fresh CPU processes` |
| 20 | `fig4_runtime_memory` | C | `median paired reduction: <pct>%` |
| 21 | `fig6_multimodel_stationarity` | Figure (suptitle) | `Multi-model recovery and stationarity signatures` |
| 22 | `fig6_multimodel_stationarity` | Row 1 (banner) | `Synthetic controls — known ground truth` |
| 23 | `fig6_multimodel_stationarity` | Row 2 (banner) | `Real EEG — exploratory stationarity signatures` |
| 24 | `fig6_multimodel_stationarity` | A | Coloured inline annotations `non-stationary, M_true=3` and `stationary control` (replaced by an ink-only legend in Panel B) |
| 25 | `fig6_multimodel_stationarity` | C | `lower is better` |
| 26 | `fig6_multimodel_stationarity` | E | `phase surrogates also increase` |
| 27 | `figS1_convergence` | Figure (suptitle) | `Fixed-budget convergence diagnostics on Table tennis` |
| 28 | `figS1_convergence` | A | `Newton phase begins` (with arrow pointing to `newt_start=50`) |
| 29 | `figS1_convergence` | A | `99% of the iteration-3,000 gain` / `median first crossing: <iter99>` |
| 30 | `figS1_convergence` | B | `per-iteration tolerance` |
| 31 | `figS1_convergence` | C | `<cap>/25 reached the iteration cap` / `<above>/25 medians above tolerance` |
| 32 | `fig4_block_size_sweep` | C (panel title parenthetical) | `(64 cores)` removed from `CPU speed vs block size (64 cores)` |
| 33 | `fig5_runtime_iterations` | B, C, D, E (x-axis parenthetical) | `(block size 65,536 samples)` removed from `Iteration budget (block size 65,536 samples)` |
| 34 | `figS2_gpu_memory` | C (panel title word) | `ratio` removed from `Allocator overhead ratio` -> `Allocator overhead` |
| 35 | `figS1_convergence` | C (y-axis tick label) | `subjects` (removed; caption explains that each point represents one Table tennis recording) |
| 36 | `fig_amica_workflow` | A, B (panel titles) | `Generative AMICA model` and `Optimisation path` (removed per Decision 29; Figure 1 uses panel letters A and B only, without panel titles) |
| 37 | `fig_amica_workflow` | A (old generative schematic) | `z_t`, `z_t ~ Cat(\pi)`, `model h`, `W^(h), c^(h), \pi^(h)`, `sources`, `A^(h)`, `observed x_t`, `x_t = A^(h) s_t + c^(h)`, `Empirical adaptive densities` (replaced by clean architecture diagram using Decision 20 notation `m` and `D`, with empirical densities moved to Panel B) |
| 38 | `fig_amica_workflow` | B (old optimisation schematic) | `EEG`, `centre + sphere / PCA rank N`, `EM loop`, `E-step / p(k,h|x)`, `M-step / update W and density`, `natural-gradient / Newton`, `iterate until tolerance or iteration cap`, `optional rejection`, `stopping status`, `full likelihood trajectory` (details belong in Methods and caption) |
| 39 | `fig_amica_workflow` | Deleted `make_amica_fig1.py` Block A | `outer mixture — z_t selects 1 of M ICA models`, `M models`, `selects`, `within model h — linear mixing`, `sources s_i`, `adaptive source density`, `shape \rho fit per source`, `the model defines a joint density:`, `p(x_t) = \Sigma_h \pi^(h) |det W^(h)| \cdot \Pi_i p_i(s_i^(h))`, `p_i(s) = \Sigma_{k=1}^K \alpha_{ik} GG(s - \mu_{ik}; \beta_{ik}, \rho_{ik})`, `M = 1 benchmark path \cdot M > 1 captures non-stationary regimes` |
| 40 | `fig_amica_workflow` | Deleted `make_amica_fig1.py` Block B | `Optimization path (maximize the data log-likelihood)`, `preprocess`, `center \cdot ZCA-sphere`, `PCA, keep C ; \kappa = T / C^2`, `EM — iterate until \Delta LL converges`, `responsibilities (K GG)`, `posterior p(h|x_t) = \pi^(h) p(x_t|h) / Z`, `log-\Sigma-exp likelihood`, `density \alpha, \mu, \beta, \rho`, `W^(h): natural-grad (\psi) then quasi-Newton (near optimum)`, `weights \pi \cdot center c`, `column rescale`, `next iteration`, `optional: likelihood-based sample rejection (off by default)`, `log-likelihood`, `until \Delta LL < \varepsilon` |
| 41 | `fig_amica_workflow` | Deleted `make_amica_fig1.py` Block C | `Software architecture`, `one API \cdot three interchangeable backends \cdot identical math`, `fit math shared across backends`, `full / chunked`, `reference`, `chunked path bounds peak memory (full = chunked numerically)`, `W \cdot maps A \cdot LL \cdot posteriors p(h|t)`, `feeds ICLabel \cdot dipole fit \cdot standard MNE-Python tooling` |
| 42 | `fig_amica_workflow` | Deleted `make_amica_fig1.py` Block D | `Validation ladder`, `each layer checked before the next claim`, `1. Fortran AMICA 1.7 parity / matched-source |r| > 0.9999`, `2. MNE + cross-backend parity / GPU = CPU = NumPy; round-trip`, `3. Real-EEG MIR advantage / 3 datasets \cdot 96 participants (Fig. 2)`, `4. Multi-model regimes / exploratory, in-sample (Fig. 5)`, `increasing scope + confidence` |
| 43 | `fig3_realeeg_benchmark` | D (Table tennis band) | Table tennis (`ds004505`) near-dipolarity was recovered by stripping NaN auxiliary digitization points and uniformly recomputing all 555 saved `*_ica.fif` fits across all three cohorts under `mne==1.12.1` (`fir` job `9049687`); Panel D plots all three cohorts (Table tennis, Eyes-closed rest, Eyes-open rest). |
| 44 | `fig4_block_size_sweep` | C, D (CPU `pyamica` FB point) | Verified true full-batch `pyamica` CPU rerun (`fir` job array `9042638_[0-2]`, `25/25 effective_chunk_t == n_samples`, `5/5` anchors within `<=10%`, `0` slow fits flagged; median `4.156 s/iter per 1M`, peak RSS `28.73 GiB`) replaced the initial `chunk_t=16,384` fallback; the CPU `pyamica` FB star is plotted in Panels C–D. |
| 45 | `figS1_convergence` | C (convergence count) | In the `0820572` Table tennis campaign, **25/25** recordings reached the 3,000-iteration cap and **25/25** had terminal 250-iteration median $\Delta\ell$ above the $10^{-9}$ per-iteration tolerance (updating the preprint's legacy 22/25 count). |
| 46 | `figS3_memory_scaling` | Single panel (formerly Fig 4C) | Moved from old Fig 4C to Supplementary Figure S3 (`figS3_memory_scaling`), with dynamic y-axis ceiling showing all 6 paired recordings (including `sub-06` full-batch at `~24.6 GiB`). Old Fig 4B (fixed-workload 100-iter audit) is retired as a figure panel (data remain in Table S4); `fig_iter_curve` and `fig_mixed_precision_comparison` figures are retired (their `.tex` tables remain). |
| 47 | `fig4_block_size_sweep` | B (GPU peak memory) | Removed `24 / 40 / 80 GiB` horizontal VRAM reference lines per Decision 43; y-axis scales cleanly to the plotted data (max `29.7 GiB`). |
| 48 | `fig5_runtime_iterations` | E (CPU log-likelihood diff) | Y-axis limits are set from `100` iterations upward so curves at `100–500` iterations remain legible; the `pAMICA` `50`-iteration point (`+0.052` nats per component per sample vs `jamica JAX (CPU)`) is rendered as an off-scale upward-triangle marker at the top edge (`x = 50`). |
| 49 | `fig6_multimodel_stationarity` | A–E | Datasets and synthetic controls are distinguished strictly by line style, marker shape, and neutral greys (`INK` / `INK_SECONDARY` / `INK_MUTED`) rather than `jamica` blue `#257de0` (Decision 38), with `"channels"` spelled out in all legend labels. |
| 50 | `fig4_block_size_sweep`, `fig5_runtime_iterations` | Fig 4 C–D; Fig 5 D–E (`Fortran AMICA`) | Removed `Fortran AMICA` from the 64-core CPU block-size and iteration sweeps because `sweep_cpu_fortran` ran single-threaded (`threads_requested=1`) vs 64 threads for the Python implementations; matched 8-thread CPU Fortran performance is reported in Table S4 (`tab_cross_implementation.tex`). |

---

## Verified Campaign Numbers for Captions

All numbers below were computed directly from the raw `jamica @ 0820572` campaign files
(not from the preprint or synthetic fixtures) so the manuscript captions carry exact,
reproducible speed-ups without cluttering the figure panels.

### `fig5_runtime_iterations` — Panel A (5 paired Table tennis `ds004505` recordings: `sub-01, sub-02, sub-04, sub-09, sub-19`)

- **Quantity plotted:** fit time (`fit_runtime_s` from 64-core EPYC 9655 `realeeg_cpu_timed` on `fir`, and `amica.fit_time_s` from H100 `realeeg_f64` / `realeeg_mixed` on `tamia`; same quantity on every row).
- **Paired speed-ups (median across the 5 recordings of `comparator fit_runtime_s / jamica GPU fit_time_s`):**
  - **`jamica JAX (GPU, float64)`** (median fit time **39.1 s**): **4.9×** faster than Picard (`4.94×`), **2.1×** faster than FastICA (`2.09×`), **1.5×** faster than extended Infomax (`1.52×`), and **108.5×** faster than `jamica JAX (CPU, float64)` (`108.48×`).
  - **`jamica JAX (GPU, mixed)`** (median fit time **24.1 s**): **7.3×** faster than Picard (`7.34×`), **3.1×** faster than FastICA (`3.11×`), **2.5×** faster than extended Infomax (`2.45×`), and **169.6×** faster than `jamica JAX (CPU, float64)` (`169.55×`).
- **Median fit times across the 5 recordings:** `jamica JAX (GPU, mixed)` **24.1 s**, `jamica JAX (GPU, float64)` **39.1 s**, extended Infomax (CPU) **59.5 s**, FastICA (CPU) **95.8 s**, Picard (CPU) **166.6 s**, `jamica JAX (CPU, float64)` **4,204 s** (`4,204.1 s`).
- **Stopping iterations (median across the 5 recordings):** Picard **63** (range 58–107), FastICA **195** (range 162–312), extended Infomax **82** (range 72–85), compared with `jamica`'s fixed **3,000**-iteration budget.

### `fig4_block_size_sweep` — Panel C (250-iteration CPU block sweep on 64-core AMD EPYC 9655)

- **Speed-ups computed from selected cohort medians** (`s/iter per 1M samples`, steady-state, after applying `slow_fit_selection.tsv` and the verified `pyamica` full-batch overlay from `fir` job array `9042638_[0-2]` without modifying raw `r1` files; single-threaded Fortran AMICA omitted from 64-core CPU sweeps and reported at matched 8 threads in Table S4):
  - **`pyamica` vs `jamica JAX (CPU, float64)`:** `pyamica` is marginally faster than `jamica JAX (CPU, float64)` only at its L3-cache block **`16,384`** (`1.066` vs `1.104 s/iter per 1M`, `0.97×`); at **true full batch** (`fir` job array `9042638_[0-2]`, `25/25 effective_chunk_t == n_samples`), `jamica JAX (CPU, float64)` is **`4.15×`** faster (`4.156` vs `1.001 s/iter per 1M`, peak RSS `28.73` vs `24.49 GiB`), and across all other evaluated blocks (`1,024`, `4,096`, and `65,536`–`1,048,576`), `jamica JAX (CPU, float64)` is **2.1×–5.4×** faster than `pyamica`.
