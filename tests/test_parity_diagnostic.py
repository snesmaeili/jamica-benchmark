from pathlib import Path

import numpy as np
import pytest

from scripts.parity.diagnose_manifest_cell import (
    parse_args,
    parse_checkpoints,
    state_snapshot,
    trajectory_metrics,
)


def test_trajectory_metrics_preserves_signed_differences_and_lengths():
    metrics = trajectory_metrics(
        np.array([-2.0, -1.5, -1.0]),
        np.array([-2.0, -1.4]),
    )

    assert metrics["reference_n_values"] == 3
    assert metrics["candidate_n_values"] == 2
    assert metrics["n_common"] == 2
    assert metrics["candidate_minus_reference"] == pytest.approx([0.0, 0.1])
    assert metrics["initial_absolute_difference"] == 0.0
    assert metrics["final_absolute_difference"] == pytest.approx(0.1)
    assert metrics["maximum_absolute_difference"] == pytest.approx(0.1)
    assert metrics["first_nonfinite_index"] is None


def test_trajectory_metrics_reports_nonfinite_values():
    metrics = trajectory_metrics(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    assert metrics["first_nonfinite_index"] == 1
    assert metrics["maximum_absolute_difference"] == 0.0


def test_parse_checkpoints_deduplicates_and_sorts():
    assert parse_checkpoints("50,1,3,3") == (1, 3, 50)


def test_parse_checkpoints_rejects_nonpositive_values():
    with pytest.raises(Exception):
        parse_checkpoints("0,1")


def test_state_snapshot_serializes_the_compared_parameter_families():
    result = {
        name: np.ones((1, 2))
        for name in ("W", "alpha", "mu", "beta", "rho", "c")
    }
    snapshot = state_snapshot(result)
    assert set(snapshot) == {"W", "alpha", "mu", "beta", "rho", "c"}
    assert snapshot["rho"] == [[1.0, 1.0]]


def test_diagnose_cli_leaves_task_index_none_for_slurm_fallback():
    args = parse_args(
        [
            "--manifest",
            "manifests/parity_cells.csv",
            "--fortran-binary",
            "fortran/amica17",
            "--output",
            "out.json",
        ]
    )
    assert args.task_index is None
