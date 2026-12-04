#!/usr/bin/env python
"""Create the prespecified Python/Fortran parity manifest.

Covers:
  - 12 single-model deterministic synthetic cells (K in {1,3,5} x {newton,natgrad} x {no-reject,reject})
  - 6 multi-model synthetic cells (M in {2,3} x 3 seeds; note R3-02 symmetry collapse pending jamica 3D init)
  - 1 independent-sphering rectangular-PCA synthetic cell (8 ch -> pcakeep=4, shared_sphere=0)
  - 5 free-init single-model synthetic cells (seeds 0..4, fix_init=0, shared_sphere=0, max_iter=500)
  - 1 real-EEG rectangular-PCA cell (ds004505 sub-01, pcakeep=32 < n_channels, shared_sphere=0)
  - 1 GPU-vs-Fortran cell (device=gpu, K=3, newton, fix_init=1)

CPU cells occupy contiguous task indices 1..25; the GPU cell is index 26.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def manifest_rows():
    # 1..12: Original 12 single-model deterministic synthetic cells
    for num_mix in (1, 3, 5):
        for do_newton in (True, False):
            for do_reject in (False, True):
                yield {
                    "cell_id": (
                        f"single_K{num_mix}_"
                        f"{'newton' if do_newton else 'natgrad'}_"
                        f"{'reject' if do_reject else 'no-reject'}"
                    ),
                    "fixture_type": "synthetic",
                    "num_models": 1,
                    "num_mix": num_mix,
                    "do_newton": int(do_newton),
                    "do_reject": int(do_reject),
                    "fix_init": 1,
                    "shared_sphere": 1,
                    "pcakeep": 6,
                    "device": "cpu",
                    "seed": 42,
                    "max_iter": 200,
                }
    # 13..18: Original 6 multi-model synthetic cells
    for num_models in (2, 3):
        for seed in (0, 1, 2):
            yield {
                "cell_id": f"multi_M{num_models}_K3_newton_seed{seed}",
                "fixture_type": "synthetic",
                "num_models": num_models,
                "num_mix": 3,
                "do_newton": 1,
                "do_reject": 0,
                "fix_init": 1,
                "shared_sphere": 1,
                "pcakeep": 6,
                "device": "cpu",
                "seed": seed,
                "max_iter": 300,
            }
    # 19: Independent ZCA sphering + rectangular PCA (pcakeep=4 < 8 channels)
    yield {
        "cell_id": "single_K3_newton_indep_sphere_pca4",
        "fixture_type": "synthetic_8ch",
        "num_models": 1,
        "num_mix": 3,
        "do_newton": 1,
        "do_reject": 0,
        "fix_init": 1,
        "shared_sphere": 0,
        "pcakeep": 4,
        "device": "cpu",
        "seed": 42,
        "max_iter": 200,
    }
    # 20..24: 5 free-init synthetic cells (converged-solution parity with spread)
    for seed in range(5):
        yield {
            "cell_id": f"free_init_K3_newton_seed{seed}",
            "fixture_type": "synthetic",
            "num_models": 1,
            "num_mix": 3,
            "do_newton": 1,
            "do_reject": 0,
            "fix_init": 0,
            "shared_sphere": 0,
            "pcakeep": 6,
            "device": "cpu",
            "seed": seed,
            "max_iter": 500,
        }
    # 25: Real-EEG rectangular PCA (ds004505 sub-01, pcakeep=32 < n_channels, indep ZCA sphere)
    yield {
        "cell_id": "real_ds004505_sub01_pca32_newton",
        "fixture_type": "ds004505_sub01",
        "num_models": 1,
        "num_mix": 3,
        "do_newton": 1,
        "do_reject": 0,
        "fix_init": 1,
        "shared_sphere": 0,
        "pcakeep": 32,
        "device": "cpu",
        "seed": 42,
        "max_iter": 200,
    }
    # 26: GPU-vs-Fortran parity cell
    yield {
        "cell_id": "gpu_K3_newton_no-reject",
        "fixture_type": "synthetic",
        "num_models": 1,
        "num_mix": 3,
        "do_newton": 1,
        "do_reject": 0,
        "fix_init": 1,
        "shared_sphere": 1,
        "pcakeep": 6,
        "device": "gpu",
        "seed": 42,
        "max_iter": 200,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = list(manifest_rows())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} cells to {args.output}")


if __name__ == "__main__":
    main()
