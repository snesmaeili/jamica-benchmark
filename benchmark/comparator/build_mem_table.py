"""Rebuild results/mem_compare/mem_comparison_table.csv from the run JSONs.

Includes both allocator-native peak VRAM (``peak_vram_gb``) and framework-neutral
whole-GPU NVML peak (``nvml_peak_vram_gb``) side by side (Decision 9), plus
``gnu_time_max_rss_gb`` (fair-comparison CPU protocol) and ``block_size``
(Decision 6).

    python benchmark/comparator/build_mem_table.py            # report only
    python benchmark/comparator/build_mem_table.py --write
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CPU_DIR = REPO / "results/mem_compare/cpu/ds004505_sub-01_mem"
GPU_DIR = REPO / "results/rt_gpu_100"
DEST = REPO / "results/mem_compare/mem_comparison_table.csv"

COLUMNS = [
    "implementation",
    "device",
    "block_size",
    "peak_rss_gb",
    "delta_rss_gb",
    "gnu_time_max_rss_gb",
    "peak_vram_gb",
    "peak_vram_reserved_gb",
    "nvml_peak_vram_gb",
    "nvml_post_init_gb",
    "steady_iter_s",
    "fit_time_s",
    "fit_time_s_includes_compile",
    "gpu_speed_metric",
    "n_iter",
]

# Row order as the manuscript table presents them: amica first, then the other
# implementations, then the Fortran reference.
ORDER = [
    "amica_python_jax",
    "amica_python_jax_chunked",
    "amica_python_jax_mixed",
    "amica_python_numpy",
    "amica_python_numpy_mixed",
    "scott_huberty_torch",
    "scott_huberty_torch_daarem",
    "pamica_torch",
    "pyamica_torch",
    "fortran_amica17",
]


def load(d: Path) -> dict[str, dict]:
    out = {}
    if not d.exists():
        return out
    for p in sorted(d.glob("*_result.json")):
        if p.name.lower().startswith("warmup_") or any(part.lower() in ("warmup", "warmups") for part in p.parts):
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("is_warmup", False):
            continue
        if rec.get("timing_valid") is False:
            print(f"  skipping {p.name}: timing_valid=false ({rec.get('timing_invalid_reason')})")
            continue
        if "error" in rec:
            print(f"  skipping {p.name}: {rec['error']}")
            continue
        out[rec["implementation"]] = rec
    return out


def fmt(v, digits: int) -> str:
    return "" if v is None else f"{float(v):.{digits}f}"


def _fmt_block(r: dict) -> str:
    bs = r.get("block_size")
    if bs is None:
        bs = (r.get("effective_config") or {}).get("block_size")
    return "" if bs is None else str(bs)


def build_rows(cpu: dict[str, dict], gpu: dict[str, dict]) -> list[dict[str, str]]:
    rows = []
    for key in ORDER:
        if key in cpu:
            r = cpu[key]
            rows.append({
                "implementation": key,
                "device": "cpu",
                "block_size": _fmt_block(r),
                "peak_rss_gb": fmt(r.get("peak_rss_gb"), 2),
                "delta_rss_gb": fmt(r.get("delta_rss_gb"), 2),
                "gnu_time_max_rss_gb": fmt(r.get("gnu_time_max_rss_gb"), 2),
                "peak_vram_gb": "",
                "peak_vram_reserved_gb": "",
                "nvml_peak_vram_gb": "",
                "nvml_post_init_gb": "",
                "steady_iter_s": fmt(r.get("steady_iter_s"), 4),
                "fit_time_s": fmt(r.get("fit_time_s"), 1),
                "fit_time_s_includes_compile": "true" if "jax" in key else "false",
                "gpu_speed_metric": "",
                "n_iter": str(r.get("n_iter", "")),
            })
    for key in ORDER:
        if key in gpu:
            r = gpu[key]
            rows.append({
                "implementation": key,
                "device": "gpu",
                "block_size": _fmt_block(r),
                "peak_rss_gb": fmt(r.get("peak_rss_gb"), 2),
                "delta_rss_gb": "",
                "gnu_time_max_rss_gb": "",
                "peak_vram_gb": fmt(r.get("peak_vram_gb"), 3),
                "peak_vram_reserved_gb": fmt(r.get("peak_vram_reserved_gb"), 3),
                "nvml_peak_vram_gb": fmt(r.get("nvml_peak_vram_gb"), 3),
                "nvml_post_init_gb": fmt(r.get("nvml_post_init_gb"), 3),
                "steady_iter_s": fmt(r.get("steady_iter_s"), 4),
                "fit_time_s": fmt(r.get("fit_time_s"), 1),
                "fit_time_s_includes_compile": "true" if "jax" in key else "false",
                "gpu_speed_metric": "steady_iter_s_and_iter_budget_slope",
                "n_iter": str(r.get("n_iter", "")),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-dir", type=Path, default=CPU_DIR)
    ap.add_argument("--gpu-dir", type=Path, default=GPU_DIR)
    ap.add_argument("--dest", type=Path, default=DEST)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    cpu, gpu = load(args.cpu_dir), load(args.gpu_dir)
    rows = build_rows(cpu, gpu)

    missing = [k for k in ORDER if k not in cpu]
    if missing:
        print(f"  CPU rows absent: {', '.join(missing)}")

    for r in rows:
        print("  " + "  ".join(f"{r[c]}" for c in COLUMNS))

    if args.write:
        args.dest.parent.mkdir(parents=True, exist_ok=True)
        with args.dest.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.dest}  ({len(rows)} rows)")
    else:
        print("(dry run; pass --write)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
