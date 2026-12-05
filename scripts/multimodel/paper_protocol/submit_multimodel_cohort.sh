#!/bin/bash
# ==============================================================================
# Multi-model H-sweep on frozen jamica (IN CAMPAIGN — Review A, Decision 4)
# ==============================================================================
# Runs on TamIA (aip-kjerbi, gpubase_bynode_b1, whole-node 4x H100 SXM 80GB,
# 48 CPUs = 12 CPUs/GPU, 4 runs/node via packed_node_runner.py --schedule pool,
# caches in $SLURM_TMPDIR, XLA_PYTHON_CLIENT_PREALLOCATE=false).
#
# Drives run_multimodel_benchmark.py: 16 PCs, full recording, 250 Hz, 2,000
# iterations, 3 mixture components, M=1..10, seed 0, --skip-underpowered,
# per-site mains notch.
#
# Approved 4-cohort campaign invocations (121 subjects x 10 models = 1,210 fits;
# packed at <=10 subjects/node -> 14 TamIA whole nodes):
#   1. Table tennis 120-ch (25 subj -> 3 nodes):
#      DS=ds004505 SUB_BASE=1  NSUB=25 OUTSUB=mmbench_ds004505      JOBNAME=mm_ds004505      bash submit_multimodel_cohort.sh
#   2. Table tennis 19-ch control (25 subj -> 3 nodes):
#      DS=ds004505 SUB_BASE=1  NSUB=25 OUTSUB=mmbench_ds004505_ch19 JOBNAME=mm_ds004505_ch19 EXTRA="--channel-subset tentwenty" bash submit_multimodel_cohort.sh
#   3. Eyes-closed ds004504 (29 subj -> 3 nodes):
#      DS=ds004504 SUB_BASE=37 NSUB=29 OUTSUB=mmbench_ds004504      JOBNAME=mm_ds004504      bash submit_multimodel_cohort.sh
#   4. Eyes-open ds004621 (42 subj -> 5 nodes):
#      DS=ds004621 SUB_BASE=1  NSUB=42 OUTSUB=mmbench_ds004621      JOBNAME=mm_ds004621      bash submit_multimodel_cohort.sh
#
# Env vars:
#   DS            dataset (ds004505 | ds004504 | ds004621)
#   SUB_BASE      first subject id (1 for ds004505/ds004621, 37 for ds004504)
#   NSUB          number of subjects (25, 25, 29, or 42)
#   OUTSUB        output subdir under $MM_RESULTS_DIR
#   JOBNAME       slurm job name
#   HMAX          max M (default 10);  EXTRA  extra runner args;  INPUT_LEVEL (bids);  SEED (0)
#   SUBJ_PER_NODE subjects packed per TamIA 4-GPU node (default 10 -> ~1.17h/node < 3h cap)
#   SBATCH_EXTRA  extra sbatch flags (e.g. "--test-only")
#
# Run ON a TamIA login node from this directory.
set -euo pipefail
: "${DS:?set DS}"; : "${SUB_BASE:?set SUB_BASE}"; : "${NSUB:?set NSUB}"
: "${OUTSUB:?set OUTSUB}"; : "${JOBNAME:?set JOBNAME}"
HMAX=${HMAX:-10}; EXTRA=${EXTRA:-}; INPUT_LEVEL=${INPUT_LEVEL:-bids}; SEED=${SEED:-0}
SUBJ_PER_NODE=${SUBJ_PER_NODE:-10}
SBATCH_EXTRA=${SBATCH_EXTRA:-}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # scripts/multimodel/paper_protocol
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
CC="$REPO_ROOT/benchmark/cc_benchmark"
[ -f "$CC/env.local" ] && source "$CC/env.local"

# TamIA whole-node 4x H100 allocation (aip-kjerbi, gpubase_bynode_b1, 3h cap, 4 runs/node).
GPU_OPTS="${AMICA_GPU_SBATCH_OPTS:---account=aip-kjerbi --partition=gpubase_bynode_b1 --nodes=1 --gpus-per-node=h100:4 --cpus-per-task=48}"
OUT="${MM_RESULTS_DIR:-/project/aip-kjerbi/$USER/jamica_tamia_multimodel}/$OUTSUB"
mkdir -p "$OUT" "$HERE/logs"
cd "$HERE"

N_NODES=$(( (NSUB + SUBJ_PER_NODE - 1) / SUBJ_PER_NODE ))
NTASK=$((NSUB * HMAX))

# shellcheck disable=SC2086
sbatch $GPU_OPTS $SBATCH_EXTRA \
    --job-name="$JOBNAME" \
    --time=03:00:00 \
    --array="${ARRAY:-0-$((N_NODES - 1))}" \
    --output=logs/%x-%A_%a.out \
    --error=logs/%x-%A_%a.err <<EOF
#!/bin/bash
set -euo pipefail
cd "$HERE"
source "$CC/tamia_env.sh"
source "$CC/assert_jamica.sh"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
SHARD=\${SLURM_ARRAY_TASK_ID:-0}
START_OFFSET=\$(( SHARD * $SUBJ_PER_NODE ))
END_OFFSET=\$(( START_OFFSET + $SUBJ_PER_NODE - 1 ))
if [ "\$END_OFFSET" -ge "$NSUB" ]; then
    END_OFFSET=\$(( $NSUB - 1 ))
fi

TMP_WORK="\${SLURM_TMPDIR:-/tmp}/mm_${JOBNAME}_\${SLURM_JOB_ID:-\$\$}_\${SHARD}"
mkdir -p "\$TMP_WORK"
MANIFEST_JSON="\${TMP_WORK}/tasks_mm_shard\${SHARD}.json"

python - "\$MANIFEST_JSON" "$DS" "$SUB_BASE" "\$START_OFFSET" "\$END_OFFSET" "$HMAX" "$SEED" "$INPUT_LEVEL" "$OUT" "$EXTRA" <<'PYGEN'
import json, shlex, sys
from pathlib import Path

manifest_out, ds, sub_base_s, start_s, end_s, hmax_s, seed_s, level, out_dir, extra_s = sys.argv[1:11]
sub_base, start_off, end_off, hmax, seed = int(sub_base_s), int(start_s), int(end_s), int(hmax_s), int(seed_s)
extra_args = shlex.split(extra_s) if extra_s.strip() else []
py_exe = sys.executable
script = str(Path("run_multimodel_benchmark.py").resolve())

tasks = []
# Schedule highest model order M first (LPT) so 4-GPU pool finishes without tail stragglers.
for h_idx, h in enumerate(range(hmax, 0, -1)):
    for s_off in range(start_off, end_off + 1):
        sid = sub_base + s_off
        tasks.append({
            "task_id": f"{ds}_sub{sid:03d}_M{h:02d}",
            "impl": f"jamica_M{h}",
            "impl_idx": s_off,
            "round_idx": h_idx,
            "env": {
                "JAX_PLATFORMS": "cuda",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            },
            "cmd": [
                py_exe, script,
                "--dataset", ds,
                "--subject", str(sid),
                "--num-models", str(h),
                "--n-components", "16",
                "--duration-sec", "0",
                "--resample", "250",
                "--max-iter", "2000",
                "--num-mix", "3",
                "--seed", str(seed),
                "--skip-underpowered",
                "--input-level", level,
                "--output-dir", out_dir,
                *extra_args,
            ],
        })

Path(manifest_out).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
print(f"[submit_multimodel_cohort] shard generated {len(tasks)} packed TamIA GPU tasks -> {manifest_out}")
PYGEN

python "$CC/packed_node_runner.py" \
    --mode gpu \
    --n-gpus 4 \
    --total-cores 48 \
    --schedule pool \
    --manifest "\$MANIFEST_JSON" \
    --out-manifest "$OUT/batch_manifest_shard\${SHARD}_\${SLURM_JOB_ID:-local}.json" \
    --log-dir "$OUT/slot_logs_shard\${SHARD}" \
    --tmp-root "\$TMP_WORK" \
    --fill-idle-slots
EOF

echo "submitted $JOBNAME : $NSUB subjects ($NTASK fits) across $N_NODES TamIA nodes (-> $OUT) with: $GPU_OPTS"
