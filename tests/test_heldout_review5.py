"""Regression tests for Review 5 held-out CV fixes (R5-01/R4-03, R5-05, R5-13, R5-18, R5-21/R4-20)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.heldout import aggregate_heldout as hagg
from scripts.heldout import run_heldout_cv as hrun

REPO = Path(__file__).resolve().parents[1]


def _parse_sbatch_array(script_path: Path) -> tuple[int, ...]:
    text = script_path.read_text(encoding="utf-8")
    match = re.search(r"^#SBATCH\s+--array=(\d+)-(\d+)", text, flags=re.MULTILINE)
    assert match is not None, f"Missing #SBATCH --array=A-B in {script_path.name}"
    start, stop = int(match.group(1)), int(match.group(2))
    return tuple(range(start, stop + 1))


def test_r5_01_r4_03_heldout_slurm_arrays_match_expected_subjects_and_datasets_yaml():
    """R5-01 / R4-03: All 3 held-out datasets use exact EXPECTED_SUBJECTS ranges."""
    datasets_cfg = yaml.safe_load((REPO / "conf" / "datasets.yaml").read_text(encoding="utf-8"))
    for ds, expected in hrun.EXPECTED_SUBJECTS.items():
        cfg_range = datasets_cfg[ds]["subject_id_range"]
        assert tuple(range(cfg_range[0], cfg_range[1] + 1)) == expected

        gpu_script = REPO / "benchmark" / "cc_benchmark" / f"submit_heldout_{ds}.sh"
        assert gpu_script.exists(), f"Missing {gpu_script}"
        assert _parse_sbatch_array(gpu_script) == expected, (
            f"{gpu_script.name} array does not match EXPECTED_SUBJECTS[{ds!r}]"
        )

        cpu_script = REPO / "benchmark" / "cc_benchmark" / f"submit_heldout_comparators_{ds}.sh"
        assert cpu_script.exists(), f"Missing companion CPU comparator script {cpu_script.name}"
        assert _parse_sbatch_array(cpu_script) == expected, (
            f"{cpu_script.name} array does not match EXPECTED_SUBJECTS[{ds!r}]"
        )


def test_r5_05_d5_legacy_heldout_retired_and_submits_use_guarded_runner():
    """R5-05 / D5: Legacy benchmark/cc_benchmark/run_heldout_cv.py retired; submits use scripts/heldout/."""
    legacy = REPO / "benchmark" / "cc_benchmark" / "run_heldout_cv.py"
    assert not legacy.exists(), "Legacy unguarded benchmark/cc_benchmark/run_heldout_cv.py must be retired"

    for ds in ("ds004504", "ds004505", "ds004621"):
        for prefix in ("submit_heldout_", "submit_heldout_comparators_"):
            script = REPO / "benchmark" / "cc_benchmark" / f"{prefix}{ds}.sh"
            assert script.exists(), f"Missing {script.name}"
            text = script.read_text(encoding="utf-8")
            assert "scripts.heldout.run_heldout_cv" in text or "scripts/heldout/run_heldout_cv.py" in text
            assert "--guard-seconds" in text
            assert "--max-iter 2000" not in text


def test_r5_18_heldout_subject_sbatch_directives_and_no_personal_path():
    """R5-18: slurm/heldout/heldout_subject.sbatch declares resources, guards vars, sources fir_env.sh."""
    sbatch = REPO / "slurm" / "heldout" / "heldout_subject.sbatch"
    text = sbatch.read_text(encoding="utf-8")
    assert re.search(r"^#SBATCH\s+--cpus-per-task=\d+", text, flags=re.MULTILINE)
    assert re.search(r"^#SBATCH\s+--mem=\S+", text, flags=re.MULTILINE)
    assert re.search(r"^#SBATCH\s+--time=\S+", text, flags=re.MULTILINE)
    assert "fir_env.sh" in text
    assert "/scratch/hamza97/" not in text
    assert '"$SLURM_CPUS_PER_TASK"' not in text  # must use ${SLURM_CPUS_PER_TASK:-...}
    assert "${CUDA_HOME:-$CUDA_ROOT}" not in text  # unguarded $CUDA_ROOT fails under set -u


def test_r5_21_r4_20_heldout_split_gpu_cpu_cli_and_slurm_accounts():
    """R5-21 / R4-20: AMICA runs on GPU; Picard/Infomax/FastICA run on rrg-kjerbi_cpu."""
    args_amica = hrun.parse_args([
        "--dataset", "ds004505", "--subject", "1", "--n-components", "8",
        "--methods", "amica", "--device", "gpu", "--output", "/tmp/a.json",
    ])
    assert tuple(args_amica.methods) == ("amica",)

    args_comp = hrun.parse_args([
        "--dataset", "ds004505", "--subject", "1", "--n-components", "8",
        "--methods", "picard", "infomax", "fastica", "--device", "cpu", "--output", "/tmp/c.json",
    ])
    assert tuple(args_comp.methods) == ("picard", "infomax", "fastica")

    for ds in ("ds004504", "ds004505", "ds004621"):
        gpu_text = (REPO / "benchmark" / "cc_benchmark" / f"submit_heldout_{ds}.sh").read_text(encoding="utf-8")
        assert "#SBATCH --account=def-kjerbi_gpu" in gpu_text
        assert "--methods amica" in gpu_text
        assert "picard" not in gpu_text.lower().split("--methods", 1)[1]

        cpu_text = (REPO / "benchmark" / "cc_benchmark" / f"submit_heldout_comparators_{ds}.sh").read_text(encoding="utf-8")
        assert "#SBATCH --account=rrg-kjerbi_cpu" in cpu_text
        assert "--gres=gpu" not in cpu_text
        assert "--methods picard infomax fastica" in cpu_text


def _write_split_record(path: Path, *, dataset: str, subject: int, methods: tuple[str, ...], hashes=None):
    offsets = {"amica": 0.6, "picard": 0.25, "infomax": 0.15, "fastica": 0.05}
    folds = []
    for fold, n_test in enumerate((100, 200)):
        entries = []
        for method in methods:
            sha = (hashes or {}).get((fold, method), f"fold-{fold}-hash")
            entries.append({
                "method": method,
                "heldout_mir": {
                    "100": {
                        "kbits_per_sec": offsets[method] + 0.1 * fold,
                        "sample_index_sha256": sha,
                    }
                },
            })
        folds.append({"fold": fold, "n_test": n_test, "methods": entries})
    payload = {
        "analysis": "post-hoc guard-banded held-out complete MIR",
        "status": "complete",
        "dataset": dataset,
        "subject": subject,
        "methods_requested": list(methods),
        "folds": folds,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_r5_21_aggregate_merges_split_amica_and_comparator_outputs(tmp_path, monkeypatch):
    """R5-21: aggregate_heldout merges separate AMICA GPU and comparator CPU JSON files cleanly."""
    monkeypatch.setattr(hagg, "EXPECTED_SUBJECTS", {"ds004505": (1, 2)})
    for sub in (1, 2):
        _write_split_record(
            tmp_path / "amica" / f"sub-{sub}.json",
            dataset="ds004505",
            subject=sub,
            methods=("amica",),
        )
        _write_split_record(
            tmp_path / "comparators" / f"sub-{sub}.json",
            dataset="ds004505",
            subject=sub,
            methods=("picard", "infomax", "fastica"),
        )

    # Strict (allow_incomplete=False) must succeed when split files together cover all methods & subjects!
    frame = hagg.load_records(tmp_path, allow_incomplete=False)
    assert set(frame["method"].unique()) == {"amica", "picard", "infomax", "fastica"}
    subjects, contrasts = hagg.aggregate(frame, n_bootstrap=200, seed=42)
    assert len(subjects) == 8  # 2 subjects x 4 methods
    assert len(contrasts) == 3  # 3 comparators
    assert "holm_p_wilcoxon" in contrasts.columns


def test_r5_21_aggregate_rejects_hash_mismatch_across_split_files(tmp_path, monkeypatch):
    """R5-21: Split AMICA vs comparator files with mismatched sample hashes are rejected."""
    monkeypatch.setattr(hagg, "EXPECTED_SUBJECTS", {"ds004505": (1,)})
    _write_split_record(
        tmp_path / "amica" / "sub-1.json",
        dataset="ds004505",
        subject=1,
        methods=("amica",),
        hashes={(0, "amica"): "hash-A"},
    )
    _write_split_record(
        tmp_path / "comparators" / "sub-1.json",
        dataset="ds004505",
        subject=1,
        methods=("picard", "infomax", "fastica"),
        hashes={(0, "picard"): "hash-B"},
    )
    with pytest.raises(RuntimeError, match="identical held-out sample indices"):
        hagg.load_records(tmp_path, allow_incomplete=False)
