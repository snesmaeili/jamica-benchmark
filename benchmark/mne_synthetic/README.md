# MNE-Native Synthetic Source-Recovery Benchmark

This benchmark evaluates whether `jamica`, Picard, Extended Infomax, and FastICA
recover **known cortical sources** projected through the MNE `sample` subject's
EEG forward model under calibrated coloured sensor noise, EOG blinks, and
extracranial far-field linear EEG cardiac QRS+T artifacts.

**Scope:** All simulations use the single-subject MNE `sample` head model
(`sample_audvis-meg-eeg-oct-6-fwd.fif`). Because MNE provides no built-in EMG
simulator, the benchmark covers calibrated coloured sensor noise, EOG blinks,
and far-field linear EEG cardiac QRS+T artifacts (`ecg_method="far_field_linear"`).

## Layout

```text
benchmark/mne_synthetic/
  configs/benchmark.json                   primary heterogeneous suite (5 conds x 20 seeds, AMICA 3k)
  configs/benchmark_amica10k.json          companion AMICA 10k-iter config
  configs/benchmark_smoketest.json         fast local smoke config
  generate_synthetic_raw.py                atomic build + cache one (condition, seed) Raw + float64 GT
  score_ground_truth.py                    shared strict Hungarian matcher + corr + SIR + KL + Amari + MIR
  run_one_synthetic.py                     entry point: (condition, seed, method) -> JSON + .fif
  aggregate_synthetic.py                   JSONs -> synthetic_results.csv + synthetic_ground_truth_long.csv
  run_figure2_topography.py                controlled Figure 2C-D shared-whitening/init audit
  figure2_topography_analysis.py           Figure 2 archive analysis + provenance CSV export
  fir_env_synthetic.sh                     fir CPU environment + fail-fast dep/data checks
  submit_jax_gpu_synthetic.sh              TamIA 4x H100 packed GPU array (aip-kjerbi)
  submit_{picard,infomax,fastica}_synthetic.sh  fir CPU comparator arrays (rrg-kjerbi_cpu, --exclude=fc30620)
  submit_figure2_topography_20seeds.sh     TamIA 4x H100 20-seed Figure 2C-D job
  submit_validate.sh                       TamIA GPU smoke validation
  tests/test_figure2_topography.py         Figure 2 unit tests (executed by CI)
```

## Benchmark Design (`configs/benchmark.json`)

- **Waveforms:** Band-pass (`1–40 Hz`) Gaussian carrier followed by exact
  Gaussian-copula inverse-CDF marginal matching across 6 non-Gaussian source
  families (`laplacian`, `student_t`, `uniform`, skewed `exponential_skewed`,
  distinct-frequency `sinusoid`, and sub-Gaussian `ar1` with `Beta(0.6, 0.6)`
  marginal), enforcing `<= 1` near-Gaussian source (`|excess kurtosis| < 0.2`).
- **5 distinct conditions:** `clean`, `noise` (AR `[1.0, -0.5, 0.1]` calibrated
  to `10 dB` sensor SNR), `noise_eog` (MNE EOG blink dipoles), `noise_ecg`
  (extracranial far-field linear EEG QRS+T projection), and `full` (noise + EOG
  + ECG). Artifact-injection failures raise loudly.
- **No cortical truncation:** `pca_n_components = 32` on `clean`/`noise` and
  `36` (`>= 32 + 3` artifact sources) on `noise_eog`/`noise_ecg`/`full`.
- **20 seeds** (`101..2020`) with per-seed cortical dipole placement
  (`label_random_state = "seed"`) and per-seed ICA initialization.
- **4 campaign methods:** `jamica` (`jax_gpu` on TamIA 4× H100) plus CPU
  comparators (`picard`, `infomax`, `fastica`) on `fir` (`--cpus-per-task=4`).

## Slurm Submission

Create `logs/` before submitting:

```bash
mkdir -p logs
sbatch submit_jax_gpu_synthetic.sh        # tamia (aip-kjerbi, gpubase_bynode_b1)
sbatch submit_picard_synthetic.sh         # fir (rrg-kjerbi_cpu, --exclude=fc30620)
sbatch submit_infomax_synthetic.sh        # fir
sbatch submit_fastica_synthetic.sh        # fir
sbatch submit_figure2_topography_20seeds.sh  # tamia
```

For 100-task arrays (`5 conditions × 20 seeds`):

```text
condition_idx = (idx - 1) // 20   # 0..4
seed_idx      = (idx - 1) %  20   # 0..19
```

## Local Smoke Test

```bash
python benchmark/mne_synthetic/run_one_synthetic.py \
    --config benchmark/mne_synthetic/configs/benchmark_smoketest.json \
    --condition full --seed 101 --method fastica \
    --results-dir /tmp/synth_smoke
```

## Ground-Truth Scoring (`score_ground_truth.py`)

- `|r_topo|` — Hungarian-matched topography correlation
- `|r_source|` — Hungarian-matched source time-course correlation
- `rmse_source_normalised` — scale-matched RMSE / `||S_true||`
- `sir_db` — `10 * log10(r^2 / (1 - r^2))`
- `symmetric_kl_pdf` — clipped, probability-space-smoothed symmetric KL
- `amari_index` — normalised Amari index of matched square `W_hat[matched] @ A_true`
- `mir_vs_truth_kbits_s` — complete subspace MIR on `A_true @ S_true`
- `mir_observed_kbits_s` — complete retained-PCA-subspace MIR on observed data
