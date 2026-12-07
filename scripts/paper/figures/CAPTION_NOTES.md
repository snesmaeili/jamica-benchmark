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
| 27 | `fig6_multimodel_stationarity` | F | `baseline` / `cooperative task` (originally `status / baseline` / `cooperative task`) |
| 28 | `fig6_multimodel_stationarity` | F | `Table tennis sub-04 | M=<M> | <N> PCs` / `2-s moving mean; illustrative` |
| 29 | `figS1_dipolarity_sensitivity` | Figure (suptitle) | `Dipolarity threshold sensitivity` |
| 30 | `figS1_dipolarity_sensitivity` | A, B, C | Per-panel sample-size annotations `$n=<N>$` |
| 31 | `figS3_convergence` | Figure (suptitle) | `Fixed-budget convergence diagnostics on Table tennis` |
| 32 | `figS3_convergence` | A | `Newton phase begins` (with arrow pointing to `newt_start=50`) |
| 33 | `figS3_convergence` | A | `99% of the iteration-3,000 gain` / `median first crossing: <iter99>` |
| 34 | `figS3_convergence` | B | `per-iteration tolerance` |
| 35 | `figS3_convergence` | C | `<cap>/25 reached the iteration cap` / `<above>/25 medians above tolerance` |
| 36 | `fig_chunk_time_memory` | C (panel title parenthetical) | `(64 cores)` removed from `CPU speed vs block size (64 cores)` |
| 37 | `fig_iterations` | A, B, C, D (x-axis parenthetical) | `(block size 65,536 samples)` removed from `Iteration budget (block size 65,536 samples)` |
| 38 | `fig_gpu_memory_decomp` | C (panel title word) | `ratio` removed from `Allocator overhead ratio` -> `Allocator overhead` |
| 39 | `figS3_convergence` | C (y-axis tick label) | `subjects` (removed; caption explains that each point represents one Table tennis recording) |

---

## Verified Campaign Numbers for Captions

All numbers below were computed directly from the raw `jamica @ 0820572` campaign files
(not from the preprint or synthetic fixtures) so the manuscript captions carry exact,
reproducible speed-ups without cluttering the figure panels.

### `fig4_runtime_memory` — Panel A (5 paired Table tennis `ds004505` recordings: `sub-01, sub-02, sub-04, sub-09, sub-19`)

- **Quantity plotted:** fit time (`fit_runtime_s` from 64-core EPYC 9655 `realeeg_cpu_timed` on `fir`, and `amica.fit_time_s` from H100 `realeeg_f64` / `realeeg_mixed` on `tamia`; same quantity on every row).
- **Paired speed-ups (median across the 5 recordings of `comparator fit_runtime_s / jamica GPU fit_time_s`):**
  - **`jamica JAX (GPU, float64)`** (median fit time **39.1 s**): **4.9×** faster than Picard (`4.94×`), **2.1×** faster than FastICA (`2.09×`), **1.5×** faster than extended Infomax (`1.52×`), and **108.5×** faster than `jamica JAX (CPU, float64)` (`108.48×`).
  - **`jamica JAX (GPU, mixed)`** (median fit time **24.1 s**): **7.3×** faster than Picard (`7.34×`), **3.1×** faster than FastICA (`3.11×`), **2.5×** faster than extended Infomax (`2.45×`), and **169.6×** faster than `jamica JAX (CPU, float64)` (`169.55×`).
- **Median fit times across the 5 recordings:** `jamica JAX (GPU, mixed)` **24.1 s**, `jamica JAX (GPU, float64)` **39.1 s**, extended Infomax (CPU) **59.5 s**, FastICA (CPU) **95.8 s**, Picard (CPU) **166.6 s**, `jamica JAX (CPU, float64)` **4,204 s** (`4,204.1 s`).
- **Stopping iterations (median across the 5 recordings):** Picard **63** (range 58–107), FastICA **195** (range 162–312), extended Infomax **82** (range 72–85), compared with `jamica`'s fixed **3,000**-iteration budget.

### `fig_chunk_time_memory` — Panel C (250-iteration CPU block sweep on 64-core AMD EPYC 9655)

- **Speed-ups computed from selected cohort medians** (`s/iter per 1M samples`, steady-state, after applying `slow_fit_selection.tsv` without modifying raw `r1` files):
  - **`jamica JAX (CPU, float64)` vs `Fortran AMICA 1.7`:** **2.8×** (`2.82×`) at block `1,024`, **3.7×** (`3.67×`) at `4,096`, **3.8×** (`3.75×`) at `16,384`, **4.7×** (`4.68×`) at `65,536`, **5.2×** (`5.17×`) at `262,144`, **6.6×** (`6.62×`) at `524,288`, **6.6×** (`6.61×`, $n = 20$) at `1,048,576`, and **5.8×** (`5.84×`) at full batch.
  - **`pyamica` vs `jamica JAX (CPU, float64)`:** `pyamica` is faster than `jamica JAX (CPU, float64)` at block **`16,384`** (`1.066` vs `1.104 s/iter per 1M`, `0.97×`) and is close to parity at **full batch** (`1.087` vs `1.001 s/iter per 1M`, where `jamica` is `1.09×` faster after `slow_fit_selection.tsv`); at all other evaluated blocks (`1,024`, `4,096`, and `65,536`–`1,048,576`), `jamica JAX (CPU, float64)` is **2.1×–5.4×** faster than `pyamica`.
