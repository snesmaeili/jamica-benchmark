#!/usr/bin/env python
"""Create the prespecified Python/Fortran parity manifest.

Covers:
  - 12 single-model deterministic synthetic cells (category=single_model; K=3
    Newton fixed-init runs 2,000 iterations per the manuscript protocol)
  - 6 symmetric multi-model cells (category=symmetric_single_model_check;
    M in {2,3} x 3 seeds under fix_init=1 where EM symmetry collapses all M
    models identically)
  - 1 independent-sphering rectangular-PCA synthetic cell (category=single_model)
  - 5 free-init single-model synthetic cells (category=free_init, seeds 0..4)
  - 1 real-EEG rectangular-PCA cell (category=single_model, ds004505 sub-01,
    64 PCs, 100 iterations per the manuscript protocol)
  - 2 Fortran build-variant check cells (seeding_only, seeding_reduction_guards;
    paired with single_K3_newton_no-reject which uses all_four_changes)
  - 1 GPU-vs-Fortran cell (category=gpu, device=gpu, K=3, newton, fix_init=1)

CPU cells occupy contiguous task indices 1..27; the GPU cell is index 28.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def manifest_rows():
    # 1..12: 12 single-model deterministic synthetic cells (K=3 Newton fixed-init = 2,000 iters)
    for num_mix in (1, 3, 5):
        for do_newton in (True, False):
            for do_reject in (False, True):
                max_iter = 2000 if (num_mix == 3 and do_newton and not do_reject) else 200
                yield {
                    "cell_id": (
                        f"single_K{num_mix}_"
                        f"{'newton' if do_newton else 'natgrad'}_"
                        f"{'reject' if do_reject else 'no-reject'}"
                    ),
                    "category": "single_model",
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
                    "max_iter": max_iter,
                    "fortran_build_variant": "all_four_changes",
                }
    # 13..18: 6 fix_init=1 symmetric multi-model check cells
    for num_models in (2, 3):
        for seed in (0, 1, 2):
            yield {
                "cell_id": f"multi_M{num_models}_K3_newton_seed{seed}",
                "category": "symmetric_single_model_check",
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
                "fortran_build_variant": "all_four_changes",
            }
    # 19: Independent ZCA sphering + rectangular PCA (pcakeep=4 < 8 channels)
    yield {
        "cell_id": "single_K3_newton_indep_sphere_pca4",
        "category": "single_model",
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
        "fortran_build_variant": "all_four_changes",
    }
    # 20..24: 5 free-init synthetic cells (converged-solution parity with spread)
    for seed in range(5):
        yield {
            "cell_id": f"free_init_K3_newton_seed{seed}",
            "category": "free_init",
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
            "fortran_build_variant": "all_four_changes",
        }
    # 25: Real-EEG rectangular PCA (ds004505 sub-01, 64 PCs, 100 iterations per paper)
    yield {
        "cell_id": "real_ds004505_sub01_pca64_newton",
        "category": "single_model",
        "fixture_type": "ds004505_sub01",
        "num_models": 1,
        "num_mix": 3,
        "do_newton": 1,
        "do_reject": 0,
        "fix_init": 1,
        "shared_sphere": 0,
        "pcakeep": 64,
        "device": "cpu",
        "seed": 42,
        "max_iter": 100,
        "fortran_build_variant": "all_four_changes",
    }
    # 26..27: Additional Fortran build-variant checks (seeding_only, seeding_reduction_guards).
    # Both variants omit Fix #3 (comp_list initialization under fix_init=1), which causes
    # upstream AMICA 1.7 to segfault/produce invalid matrices when fix_init=1 (verified in
    # fir job 8657449). Matches the paper's patch-sensitivity protocol (fix_init=0, 2000 iters).
    for variant in ("seeding_only", "seeding_reduction_guards"):
        yield {
            "cell_id": f"single_K3_newton_build_{variant}",
            "category": "fortran_build_variant",
            "fixture_type": "synthetic",
            "num_models": 1,
            "num_mix": 3,
            "do_newton": 1,
            "do_reject": 0,
            "fix_init": 0,
            "shared_sphere": 1,
            "pcakeep": 6,
            "device": "cpu",
            "seed": 42,
            "max_iter": 2000,
            "fortran_build_variant": variant,
        }
    # 28: GPU-vs-Fortran parity cell
    yield {
        "cell_id": "gpu_K3_newton_no-reject",
        "category": "gpu",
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
        "fortran_build_variant": "all_four_changes",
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
