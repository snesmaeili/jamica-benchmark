# MNE-native synthetic source-recovery benchmark

This benchmark sits between the Fortran AMICA 1.7 parity fixture and the real
`ds004505` benchmark (`benchmark/cc_benchmark/`). It tests whether `jamica`
(AMICA-Python), Picard, Extended Infomax, and FastICA can recover **known
cortical sources** projected through the MNE `sample` subject's EEG forward
model under calibrated coloured sensor noise, EOG blinks, and EEG-projected
cardiac QRS artifacts.

**Honest scope.** All simulations use the single-subject MNE `sample` head
model (`sample_audvis-meg-eeg-oct-6-fwd.fif`). MNE provides no built-in EMG /
muscle artifact simulator, so this benchmark covers calibrated coloured sensor
noise + EOG blinks + extracranial far-field linear EEG cardiac QRS+T artifacts
(`ecg_method="far_field_linear"`) only.

## Layout

```
benchmark/mne_synthetic/
  configs/benchmark_v2.json           primary v2 heterogeneous suite (5 conds x 20 seeds, AMICA 3k)
  configs/benchmark_v2_amica10k.json  companion v2 AMICA 10k-iter config
  configs/benchmark_v2_smoketest.json fast local v2 smoke config
  configs/benchmark_v1*.json          supplementary legacy v1 configs (3 distinct conditions x 10 seeds)
  generate_synthetic_raw.py           atomic build + cache one (condition, seed) Raw + float64 GT
  score_ground_truth.py               shared strict Hungarian matcher + corr + SIR + KL + Amari + MIR
  run_one_synthetic.py                entry-point: (condition, seed, method) -> JSON + .fif
  aggregate_synthetic.py              JSONs -> synthetic_results.csv + synthetic_ground_truth_long.csv
  run_figure2_topography.py           controlled Figure 2C-D shared-whitening/init audit
  figure2_topography_analysis.py      Figure 2 archive analysis + provenance CSV export
  run_topography_trajectory.py        single continuing AMICA trajectory over Figure 2 fixture
  fir_env_synthetic.sh                fir cluster environment + fail-fast dep/data checks
  submit_{jax_gpu,picard,infomax,fastica}_synthetic.sh  4 campaign Slurm array scripts (4 CPUs each)
  submit_figure2_topography.sh        Figure 2C-D H100 regeneration job
  submit_topography_trajectory.sh     Figure 2 trajectory H100 job
  submit_validate.sh                  1-task MIG smoke gate
  tests/test_figure2_topography.py    Figure 2 unit tests (executed by CI)
```

## Primary v2 suite vs supplementary v1 suite

- **v2 (primary — `configs/benchmark_v2.json`):**
  - **Waveforms:** Band-pass (`1-40 Hz`) Gaussian carrier followed by exact
    Gaussian-copula inverse-CDF marginal matching across 6 source families
    (`laplacian`, `student_t`, `uniform`, genuinely skewed `exponential_skewed`,
    distinct-frequency `sinusoid`, and truly sub-Gaussian `ar1` with `Beta(0.6, 0.6)`
    marginal), enforcing `<= 1` near-Gaussian source (`|excess kurtosis| < 0.2`).
  - **5 genuinely distinct conditions:** `clean`, `noise` (unit-leading AR
    `[1.0, -0.5, 0.1]` calibrated to `10 dB` sensor SNR via `noise_scale=1.0`),
    `noise_eog` (MNE EOG blink dipoles), `noise_ecg` (extracranial far-field
    linear EEG projection of a QRS+T cardiac waveform, `ecg_method="far_field_linear"`),
    and `full` (noise + EOG + ECG).
    Artifact-injection failures raise loudly (never swallowed).
  - **No cortical truncation:** `pca_n_components = 32` on `clean`/`noise` and
    `36` (`>= 32 + 3` artifact sources) on `noise_eog`/`noise_ecg`/`full`.
  - **20 seeds** (`101..2020`) with per-seed cortical dipole placement
    (`label_random_state = "seed"`) and per-seed ICA init (`ica_random_state_mode = "seed"`).
  - **4 campaign methods:** AMICA on `jax_gpu` (`submit_jax_gpu_synthetic.sh`)
    plus CPU comparators (`picard`, `infomax`, `fastica`) standardized to
    `--cpus-per-task=4` (`submit_jax_cpu_synthetic.sh` and
    `submit_numpy_cpu_synthetic.sh` were removed from the paper campaign;
    `jax_cpu`/`numpy_cpu` remain available in configs for local smoke testing).
- **v1 (supplementary — `configs/benchmark_v1*.json`):**
  - Retained for back-comparison with archived runs, restricted to its **3
    distinct conditions** (`clean`, `noise`, `noise_eog`; v1 `noise_ecg` and
    `full` were removed because MNE's `add_ecg` unconditionally fails on
    EEG-only `Raw`). Note that v1's pre-filter white draws attenuate excess
    kurtosis by ~89% (`+3.0 -> +0.32`), and `v1_mixed` contains 5 Gaussian `ar1`
    sources and symmetric `exponential_signed`.

## Slurm array index -> (condition, seed)

Before submitting any job on `fir`, create the Slurm log directory:

```bash
mkdir -p logs
```

For `benchmark_v2.json` (`--array=1-100%20`, 5 conditions x 20 seeds):

```
condition_idx = (idx - 1) // 20   # 0..4
seed_idx      = (idx - 1) %  20   # 0..19
```

For supplementary `benchmark_v1.json` (3 conditions x 10 seeds), override
`--array=1-30%20` and `AMICA_SYNTH_CONFIG=configs/benchmark_v1.json`.

## Protocol note (`run_one_synthetic.py` vs `run_figure2_topography.py`)

- `run_one_synthetic.py` runs each library's native MNE-integration path
  (`jamica.fit_ica` with explicit `dtype="float64"`, `num_mix=3`, `chunk_size`,
  MNE PCA + component scaling vs `mne.preprocessing.ICA.fit` for comparators).
- `run_figure2_topography.py` applies a single shared external PCA whitener and
  orthogonal QR `w0` (`do_sphere=False`) across every solver, asserting `w0`
  immutability and orthogonality after every fit.

## Local smoke test

From the repository root:

```bash
python benchmark/mne_synthetic/run_one_synthetic.py \
    --config benchmark/mne_synthetic/configs/benchmark_v2_smoketest.json \
    --condition full --seed 101 --method fastica \
    --results-dir /tmp/synth_v2_smoke
```

## Ground-truth scoring

Per fit, per matched source pair (`score_ground_truth.py`):

- `|r_topo|`                  Hungarian-matched topography correlation (strict shared matcher)
- `|r_source|`                Hungarian-matched source-time-course correlation
- `rmse_source_normalised`    scale-matched RMSE / ||S_true||
- `sir_db`                    `10 * log10(r^2 / (1 - r^2))`
- `symmetric_kl_pdf`          clipped, probability-space-smoothed symmetric KL of source PDFs
- `amari_index`               normalised Amari index of matched square `W_hat[matched] @ A_true`
- `mir_vs_truth_kbits_s`      complete subspace MIR on `A_true @ S_true` (plus `cond_W_sub`)
- `mir_observed_kbits_s`      complete retained-PCA-subspace MIR on observed sensor data
