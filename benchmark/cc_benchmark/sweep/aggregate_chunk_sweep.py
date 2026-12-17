#!/usr/bin/env python3
"""Aggregate the all-implementation block-size sweep (chunk_sweep_cell.py output)
into tidy per-cell and summary CSVs with hardware/thread homogeneity enforcement
(R1-04 / Decision D3).

Enforces ``verify_provenance_homogeneity(rows)`` so results from different CPU
microarchitectures (e.g. Narval Zen 2 vs fir Zen 5), different GPU models, or
mismatched CPU thread counts are NEVER silently spliced together.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CELL_RE = re.compile(r"^c(?P<chunk>\d+|full|auto)_i(?P<iter>\d+)_r(?P<rep>\d+)$")
RES_RE = re.compile(
    r"^(?P<key>amica_python_jax(?:_mixed)?(?:_chunked)?|amica_python_numpy(?:_mixed)?|pamica_torch|pyamica_torch|"
    r"scott_huberty_torch(?:_daarem)?|fortran_amica17|neuromechanist_numpy)"
    r"_(?P<subject>sub-\d+|mne_sample)_seed(?P<seed>\d+)_result\.json$"
)
KEY_TO_IMPL = {
    "amica_python_jax": "jamica_fullbatch",
    "amica_python_jax_chunked": "jamica",
    "amica_python_jax_mixed": "jamica_mixed_fullbatch",
    "amica_python_jax_mixed_chunked": "jamica_mixed",
    "amica_python_numpy": "jamica_numpy",
    "amica_python_numpy_mixed": "jamica_numpy_mixed",
    "pamica_torch": "pamica",
    "pyamica_torch": "pyamica",
    "scott_huberty_torch": "amica_python",
    "scott_huberty_torch_daarem": "amica_python_daarem",
    "fortran_amica17": "fortran",
    "neuromechanist_numpy": "neuromechanist",
}
GIB = 1024 ** 3
EXT_CHUNKS = (262144, 524288, 1048576)
LABEL = {262144: "262K", 524288: "512K", 1048576: "1M", "fullbatch": "full"}


def _f(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _med(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def _pct(vals, q):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.percentile(v, q)) if v else None


def _fmt(x, nd=6):
    return "" if x is None else (f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x))


def verify_provenance_homogeneity(rows: list[dict]) -> None:
    """Assert every row compared within a device shares the same hardware & thread policy (R1-04).

    Raises ``ValueError`` if CPU models, GPU models, or CPU ``threads_requested``
    differ across rows for the same device.
    """
    by_dev: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_dev[str(r.get("device", "unknown"))].append(r)

    for dev, drows in by_dev.items():
        if dev == "cpu":
            cpu_models = {str(r["cpu_model"]).strip() for r in drows if r.get("cpu_model")}
            if len(cpu_models) > 1:
                raise ValueError(
                    f"Cross-cluster/CPU hardware contamination in CPU sweep: "
                    f"multiple CPU models detected: {sorted(cpu_models)}"
                )
            parallel_threads = {
                int(r["threads_requested"])
                for r in drows
                if r.get("threads_requested") is not None
                and str(r.get("impl", "")).lower() not in ("fortran", "fortran_amica17")
            }
            if len(parallel_threads) > 1:
                raise ValueError(
                    f"Mismatched CPU thread counts in CPU sweep: "
                    f"multiple parallel threads_requested values detected: {sorted(parallel_threads)}"
                )
            fortran_threads = {
                int(r["threads_requested"])
                for r in drows
                if r.get("threads_requested") is not None
                and str(r.get("impl", "")).lower() in ("fortran", "fortran_amica17")
            }
            if len(fortran_threads) > 1 or (
                fortran_threads
                and parallel_threads
                and fortran_threads != {1}
                and fortran_threads != parallel_threads
            ):
                raise ValueError(
                    f"Mismatched Fortran CPU thread counts in CPU sweep: "
                    f"fortran={sorted(fortran_threads)} vs parallel={sorted(parallel_threads)} "
                    "(Fortran must either match parallel threads or run single-threaded T=1)"
                )
        elif dev == "gpu":
            gpu_models = {str(r["gpu_slice"]).strip() for r in drows if r.get("gpu_slice")}
            if len(gpu_models) > 1:
                raise ValueError(
                    f"Cross-cluster/GPU hardware contamination in GPU sweep: "
                    f"multiple GPU models detected: {sorted(gpu_models)}"
                )


def _is_warmup(path: Path, doc: dict | None = None) -> bool:
    if any(part.lower() in ("warmup", "warmups") for part in path.parts) or path.name.lower().startswith("warmup_"):
        return True
    return bool(isinstance(doc, dict) and doc.get("is_warmup", False))


def load_cells(root: Path) -> list[dict]:
    rows = []
    for device in ("gpu", "cpu"):
        ddir = root / device
        if not ddir.is_dir():
            continue
        for cell_dir in sorted(ddir.iterdir()):
            if cell_dir.name.lower() in ("warmup", "warmups"):
                continue
            m = CELL_RE.match(cell_dir.name)
            if not m:
                continue
            for f in sorted(cell_dir.glob("*_result.json")):
                if _is_warmup(f):
                    continue
                rm = RES_RE.match(f.name)
                if not rm:
                    continue
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except Exception as e:
                    print(f"[agg] unreadable {f}: {e}")
                    continue
                if _is_warmup(f, d):
                    continue
                if d.get("timing_valid") is False:
                    print(f"[agg] skip timing_valid=false {f}: {d.get('timing_invalid_reason')}")
                    continue
                if "error" in d:
                    print(f"[agg] error cell {f}: {d.get('error')}")
                    continue
                chunk = "fullbatch" if m["chunk"] == "full" else ("auto" if m["chunk"] == "auto" else int(m["chunk"]))
                # Drop amica_python_numpy (float64) at block 65,536 per campaign decision
                # (20 partial i500 files stay on tape only; paper reports NumPy f64 at auto
                # and NumPy mixed across all 65,536 iteration budgets).
                if rm["key"] == "amica_python_numpy" and chunk == 65536:
                    continue
                impl = KEY_TO_IMPL.get(rm["key"], rm["key"])
                n_iter = int(d.get("n_iter") or 0)
                fit = _f(d.get("fit_time_s"))
                steady = _f(d.get("steady_iter_s"))
                n_samples = int(d.get("n_samples") or 0)
                s_per_iter = steady if steady is not None else ((fit / n_iter) if (fit is not None and n_iter) else None)
                s_per_iter_per_1m = (
                    (s_per_iter / (n_samples / 1e6))
                    if (s_per_iter is not None and n_samples > 0)
                    else None
                )
                vs = d.get("vram_stats") or {}
                pool = _f(vs.get("peak_pool_bytes"))
                prov = d.get("provenance") or {}
                eff_cfg = d.get("effective_config") or {}
                eff_chunk_t = eff_cfg.get("effective_chunk_t", d.get("block_size"))
                rows.append({
                    "device": device,
                    "cell": cell_dir.name,
                    "raw_impl": rm["key"],
                    "impl": impl,
                    "dtype": d.get("dtype", "mixed" if "mixed" in impl else "float64"),
                    "estep_path": d.get("estep_path"),
                    "chunk": chunk,
                    "effective_chunk_t": eff_chunk_t,
                    "rep": int(m["rep"]),
                    "subject": rm["subject"],
                    "fit_time_s": fit,
                    "s_per_iter": (fit / n_iter) if (fit is not None and n_iter) else None,
                    "s_per_iter_per_1m": s_per_iter_per_1m,
                    "ll_final": _f(d.get("ll_final")),
                    "n_iter": n_iter,
                    "max_iter": int(d.get("max_iter") or m["iter"]),
                    "n_samples": n_samples,
                    "nvml_gb": _f(d.get("nvml_peak_vram_gb")),
                    "alloc_gb": _f(d.get("peak_vram_gb")),
                    "pool_gb": (pool / GIB) if pool is not None else _f(d.get("peak_vram_reserved_gb")),
                    "ctx_gb": _f(d.get("nvml_post_init_gb")),
                    "rss_gb": _f(d.get("peak_rss_gb")),
                    "gnu_time_rss_gb": _f(d.get("gnu_time_max_rss_gb")),
                    "clamped": int(isinstance(chunk, int) and chunk >= n_samples > 0),
                    "budget": int(m["iter"]),
                    "cpu_model": prov.get("cpu_model"),
                    "gpu_slice": prov.get("gpu_slice"),
                    "threads_requested": d.get("threads_requested"),
                    "hostname": prov.get("hostname"),
                    "source_run": "r1",
                    "file": str(f),
                })
    return rows


def load_slow_fit_selection(tsv_path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    """Load ``slow_fit_selection.tsv`` keyed by ``(cell, impl, subject)``."""
    selection: dict[tuple[str, str, str], dict[str, str]] = {}
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        required = {"cell", "impl", "subject", "chosen"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"{tsv_path}: missing required columns {sorted(required - set(reader.fieldnames or ()))}"
            )
        for row in reader:
            cell = row["cell"].strip()
            impl = row["impl"].strip()
            subject = row["subject"].strip()
            chosen = row["chosen"].strip().lower()
            if chosen not in ("r1", "r2"):
                raise ValueError(f"{tsv_path}: invalid chosen={chosen!r} for {(cell, impl, subject)}")
            selection[(cell, impl, subject)] = dict(row)
    return selection


def apply_slow_fit_selection(
    rows: list[dict],
    selection_tsv: Path,
    rerun_root: Path,
) -> list[dict]:
    """Overlay selected ``r2`` fits from ``rerun_root`` without mutating any ``r1`` files."""
    selection = load_slow_fit_selection(selection_tsv)
    r2_rows = load_cells(rerun_root)
    r2_index: dict[tuple[str, str, str], dict] = {}
    for rr in r2_rows:
        rr_copy = dict(rr)
        rr_copy["source_run"] = "r2"
        r2_index[(rr["cell"], rr["raw_impl"], rr["subject"])] = rr_copy
        r2_index[(rr["cell"], rr["impl"], rr["subject"])] = rr_copy

    out: list[dict] = []
    applied = 0
    for r in rows:
        key_raw = (r.get("cell", ""), r.get("raw_impl", r["impl"]), r["subject"])
        key_mapped = (r.get("cell", ""), r["impl"], r["subject"])
        sel = selection.get(key_raw) or selection.get(key_mapped)
        if sel is not None and sel["chosen"].strip().lower() == "r2":
            replacement = r2_index.get(key_raw) or r2_index.get(key_mapped)
            if replacement is None:
                raise FileNotFoundError(
                    f"slow_fit_selection chose r2 for {key_raw}, but no matching result found under {rerun_root}"
                )
            out.append(dict(replacement))
            applied += 1
        else:
            rc = dict(r)
            rc.setdefault("source_run", "r1")
            out.append(rc)

    expected_r2 = sum(1 for v in selection.values() if v["chosen"].strip().lower() == "r2")
    if applied != expected_r2:
        raise ValueError(
            f"slow_fit_selection requested {expected_r2} r2 replacements, but matched {applied} base rows"
        )
    return out


def apply_pyamica_fullbatch_overlay(
    rows: list[dict],
    r1_rows: list[dict],
    overlay_root: Path,
) -> tuple[list[dict], list[dict]]:
    """Replace CPU ``pyamica`` ``fullbatch`` rows from a verified rerun directory.

    Fails closed if ``overlay_root`` has zero CPU ``pyamica`` ``fullbatch`` cells
    or if ANY overlay cell has ``effective_chunk_t != n_samples``.
    """
    ov_all = load_cells(overlay_root)
    ov_fb = [
        r for r in ov_all
        if r["device"] == "cpu" and r["impl"] == "pyamica" and r["chunk"] == "fullbatch"
    ]
    if not ov_fb:
        raise FileNotFoundError(
            f"No CPU pyamica fullbatch cells found under {overlay_root}"
        )
    ov_index: dict[tuple[int, str], dict] = {}
    for rr in ov_fb:
        eff = rr.get("effective_chunk_t")
        ns = int(rr.get("n_samples") or 0)
        if eff is None or ns <= 0 or int(eff) != ns:
            raise ValueError(
                f"pyamica full-batch overlay FAILED verification for {rr['subject']}: "
                f"effective_chunk_t={eff!r} != n_samples={ns}"
            )
        rr_copy = dict(rr)
        rr_copy["source_run"] = "pyamica_fullbatch_rerun"
        ov_index[(int(rr["budget"]), str(rr["subject"]))] = rr_copy

    def _replace(target: list[dict]) -> list[dict]:
        replaced_keys: set[tuple[int, str]] = set()
        out_list: list[dict] = []
        for r in target:
            if r["device"] == "cpu" and r["impl"] == "pyamica" and r["chunk"] == "fullbatch":
                key = (int(r["budget"]), str(r["subject"]))
                if key in ov_index:
                    out_list.append(dict(ov_index[key]))
                    replaced_keys.add(key)
                    continue
            out_list.append(r)
        # Append any overlay subjects not previously present in base
        for key, rec in sorted(ov_index.items()):
            if key not in replaced_keys:
                out_list.append(dict(rec))
        return out_list

    return _replace(rows), _replace(r1_rows)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[agg] wrote {path} ({len(rows)} rows)")


def mem_of(r: dict):
    if r["device"] == "gpu":
        return r["nvml_gb"] if r["nvml_gb"] is not None else r["alloc_gb"]
    return r["gnu_time_rss_gb"] if r.get("gnu_time_rss_gb") is not None else r["rss_gb"]


BLOCK_SWEEP_BUDGET = {"cpu": 250, "gpu": 3000}


def summarize(rows: list[dict], r1_rows: list[dict] | None = None) -> list[list]:
    """One row per ``(device, budget, impl, chunk)``: selected medians + unselected ``r1`` spread.

    Grouping by ``budget`` (iteration count) ensures ``c65536`` rows from different
    iteration budgets are never mixed together. When ``r1_rows`` is supplied (the
    pre-selection ``r1`` sample), ``s_per_iter_per_1m_p25_r1``, ``p75_r1``, and
    ``iqr_r1`` report the spread of the unselected ``r1`` sample alongside the
    post-selection median and selected-sample quartiles.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["device"], int(r["budget"]), r["impl"], r["chunk"])].append(r)

    r1_groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in (r1_rows if r1_rows is not None else rows):
        r1_groups[(r["device"], int(r["budget"]), r["impl"], r["chunk"])].append(r)

    out = []
    for (device, budget, impl, chunk), rs in sorted(
        groups.items(),
        key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], str(kv[0][3]).zfill(12)),
    ):
        by_subj: dict[str, list[dict]] = defaultdict(list)
        for r in rs:
            by_subj[r["subject"]].append(r)
        subj_t = [_med([x["fit_time_s"] for x in v]) for v in by_subj.values()]
        subj_norm = [_med([x.get("s_per_iter_per_1m") for x in v]) for v in by_subj.values()]
        sel_p25 = _pct(subj_norm, 25)
        sel_p75 = _pct(subj_norm, 75)
        sel_iqr = (sel_p75 - sel_p25) if (sel_p25 is not None and sel_p75 is not None) else None

        r1_rs = r1_groups.get((device, budget, impl, chunk), rs)
        r1_by_subj: dict[str, list[dict]] = defaultdict(list)
        for r in r1_rs:
            r1_by_subj[r["subject"]].append(r)
        r1_norm = [_med([x.get("s_per_iter_per_1m") for x in v]) for v in r1_by_subj.values()]
        r1_p25 = _pct(r1_norm, 25)
        r1_p75 = _pct(r1_norm, 75)
        r1_iqr = (r1_p75 - r1_p25) if (r1_p25 is not None and r1_p75 is not None) else None

        out.append([
            device, budget, impl, chunk, len(rs), len(by_subj), "|".join(sorted(by_subj)),
            _fmt(_med([r["fit_time_s"] for r in rs])), _fmt(_med(subj_t)), _fmt(_pct(subj_t, 25)), _fmt(_pct(subj_t, 75)),
            _fmt(_med([mem_of(r) for r in rs])), _fmt(_med([r["s_per_iter"] for r in rs])), _fmt(_med([r["ll_final"] for r in rs])),
            min(r["n_iter"] for r in rs), _fmt(_med([float(r["n_iter"]) for r in rs])), max(r["n_iter"] for r in rs),
            min(r["n_samples"] for r in rs), max(r["n_samples"] for r in rs),
            _fmt(_med(subj_norm)),
            _fmt(sel_p25), _fmt(sel_p75), _fmt(sel_iqr),
            _fmt(r1_p25), _fmt(r1_p75), _fmt(r1_iqr),
        ])
    return out


SUMMARY_HEADER = [
    "device", "max_iter", "impl", "chunk", "n_cells", "n_subjects", "subjects", "t_pooled_median", "t_subj_median",
    "t_subj_p25", "t_subj_p75", "mem_median", "s_per_iter_median", "ll_median", "n_iter_min",
    "n_iter_median", "n_iter_max", "n_samples_min", "n_samples_max",
    "s_per_iter_per_1m_median",
    "s_per_iter_per_1m_p25_selected", "s_per_iter_per_1m_p75_selected", "s_per_iter_per_1m_iqr_selected",
    "s_per_iter_per_1m_p25_r1", "s_per_iter_per_1m_p75_r1", "s_per_iter_per_1m_iqr_r1",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="sweep out-root (contains gpu/ and/or cpu/)")
    ap.add_argument("--tag", default="fir_unified")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[2] / "comparator" / "results" / "xperf_chunksize" / "raw")
    ap.add_argument("--slow-fit-selection", type=Path, default=None,
                    help="Optional slow_fit_selection.tsv overlay table (selects r2 fits without mutating r1).")
    ap.add_argument("--rerun-root", type=Path, default=None,
                    help="Rerun out-root (contains cpu/ and/or gpu/) required when --slow-fit-selection chooses any r2.")
    ap.add_argument("--pyamica-fullbatch-overlay", type=Path, default=None,
                    help="Optional verified pyamica CPU full-batch rerun root (replaces broken chunk_t=16384 FB cells).")
    ap.add_argument("--allow-mixed-hardware", action="store_true",
                    help="Override R1-04 homogeneity check (diagnostic inspection of legacy archives only).")
    args = ap.parse_args(argv)

    r1_rows = load_cells(args.root)
    if not r1_rows:
        raise SystemExit(f"no result cells under {args.root}")
    rows = r1_rows
    if args.slow_fit_selection is not None:
        if args.rerun_root is None:
            raise SystemExit("--rerun-root is required when --slow-fit-selection is provided")
        rows = apply_slow_fit_selection(r1_rows, args.slow_fit_selection, args.rerun_root)
    if args.pyamica_fullbatch_overlay is not None:
        rows, r1_rows = apply_pyamica_fullbatch_overlay(rows, r1_rows, args.pyamica_fullbatch_overlay)
    if not args.allow_mixed_hardware:
        verify_provenance_homogeneity(rows)
    print(f"[agg] {len(rows)} cells (hardware homogeneity verified)")

    for device in ("gpu", "cpu"):
        drows = [r for r in rows if r["device"] == device]
        dr1 = [r for r in r1_rows if r["device"] == device]
        if not drows:
            continue
        write_csv(
            args.out_dir / f"{args.tag}_{device}_percell.csv",
            [
                "device", "impl", "chunk", "rep", "subject", "fit_time_s", "s_per_iter", "s_per_iter_per_1m",
                "ll_final", "n_iter", "max_iter", "n_samples", "mem_gb", "nvml_gb", "alloc_gb", "pool_gb",
                "ctx_gb", "rss_gb", "gnu_time_rss_gb", "clamped", "cpu_model", "gpu_slice", "threads_requested",
                "source_run",
            ],
            [
                [
                    r["device"], r["impl"], r["chunk"], r["rep"], r["subject"], _fmt(r["fit_time_s"]),
                    _fmt(r["s_per_iter"]), _fmt(r.get("s_per_iter_per_1m")), _fmt(r["ll_final"]), r["n_iter"],
                    r["max_iter"], r["n_samples"], _fmt(mem_of(r)), _fmt(r["nvml_gb"]), _fmt(r["alloc_gb"]),
                    _fmt(r["pool_gb"]), _fmt(r["ctx_gb"]), _fmt(r["rss_gb"]), _fmt(r["gnu_time_rss_gb"]),
                    r["clamped"], r["cpu_model"] or "", r["gpu_slice"] or "", r["threads_requested"] or "",
                    r.get("source_run", "r1"),
                ]
                for r in drows
            ],
        )
        budgets = sorted({r["budget"] for r in drows})
        for it in budgets:
            brows = [r for r in drows if r["budget"] == it]
            br1 = [r for r in dr1 if r["budget"] == it]
            write_csv(args.out_dir / f"{args.tag}_{device}_i{it}_summary.csv", SUMMARY_HEADER, summarize(brows, br1))

        # Dedicated block-size sweep table: strictly the single canonical block-sweep budget
        canonical_it = BLOCK_SWEEP_BUDGET.get(device)
        main_it = canonical_it if canonical_it in budgets else max(budgets, key=lambda b: sum(1 for r in drows if r["budget"] == b))
        block_rows = [r for r in drows if r["budget"] == main_it]
        block_r1 = [r for r in dr1 if r["budget"] == main_it]
        write_csv(
            args.out_dir / f"{args.tag}_{device}_block_sweep_summary.csv",
            SUMMARY_HEADER,
            summarize(block_rows, block_r1),
        )

        # Dedicated iteration-sweep table: c65536 rows grouped per iteration budget
        iter_rows = [r for r in drows if r["chunk"] == 65536]
        iter_r1 = [r for r in dr1 if r["chunk"] == 65536]
        if iter_rows:
            write_csv(
                args.out_dir / f"{args.tag}_{device}_iter_sweep_summary.csv",
                SUMMARY_HEADER,
                summarize(iter_rows, iter_r1),
            )
        impls_present = sorted({r["impl"] for r in drows})
        ext = []
        for chunk in (*EXT_CHUNKS, "fullbatch"):
            for impl in impls_present:
                sel = [
                    r for r in drows
                    if r["budget"] == main_it and r["impl"] == impl and r["chunk"] == chunk
                    and (chunk == "fullbatch" or r["n_samples"] > chunk)
                ]
                if not sel:
                    continue
                fits = [r["fit_time_s"] for r in sel]
                ext.append([
                    impl, chunk, LABEL[chunk], len(sel), _fmt(_med(fits), 3), _fmt(_pct(fits, 25), 3),
                    _fmt(_pct(fits, 75), 3), _fmt(_med([r["s_per_iter"] for r in sel]), 4),
                    _fmt(_med([r["ll_final"] for r in sel]), 4), _fmt(_med([r["ctx_gb"] for r in sel]), 3),
                    _fmt(_med([r["alloc_gb"] for r in sel]), 3), _fmt(_med([r["pool_gb"] for r in sel]), 3),
                    _fmt(_med([r["nvml_gb"] for r in sel]), 3), _fmt(_med([r["rss_gb"] for r in sel]), 3),
                ])
        write_csv(
            args.out_dir / f"{args.tag}_{device}_ext_summary.csv",
            ["impl", "chunk", "label", "n", "fit", "fit_p25", "fit_p75", "spi", "ll", "ctx", "alloc", "reserved", "nvml", "rss"],
            ext,
        )
        if device == "gpu":
            mem, dec = [], []
            groups: dict[tuple, list[dict]] = defaultdict(list)
            for r in drows:
                if r["budget"] == main_it:
                    groups[(r["impl"], r["chunk"])].append(r)
            for (impl, chunk), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]).zfill(12))):
                nv = [r["nvml_gb"] for r in rs if r["nvml_gb"] is not None]
                mem.append([
                    impl, chunk, main_it, len(rs), _fmt(_med(nv)), _fmt(min(nv) if nv else None),
                    _fmt(max(nv) if nv else None), _fmt(_med([r["alloc_gb"] for r in rs])),
                ])
                dec.append([
                    impl, chunk, len(rs), _fmt(_med([r["ctx_gb"] for r in rs]), 3),
                    _fmt(_med([r["alloc_gb"] for r in rs]), 3), _fmt(_med([r["pool_gb"] for r in rs]), 3),
                    _fmt(_med(nv), 3),
                ])
            write_csv(
                args.out_dir / f"{args.tag}_gpumem_summary.csv",
                ["impl", "chunk", "source_iter", "n", "nvml_median", "nvml_min", "nvml_max", "alloc_median"],
                mem,
            )
            write_csv(
                args.out_dir / f"{args.tag}_gpumem_decomp.csv",
                ["impl", "chunk", "n", "context_nvml_post_init_gb", "live_alloc_gb", "reserved_gb", "nvml_total_gb"],
                dec,
            )

    print("\ndevice impl                 chunk       iter   n  t_subj_med   s/iter    ll_med    mem_med")
    for device in ("gpu", "cpu"):
        drows = [r for r in rows if r["device"] == device]
        dr1 = [r for r in r1_rows if r["device"] == device]
        if not drows:
            continue
        budgets = sorted({r["budget"] for r in drows})
        canonical_it = BLOCK_SWEEP_BUDGET.get(device)
        main_it = canonical_it if canonical_it in budgets else max(budgets, key=lambda b: sum(1 for r in drows if r["budget"] == b))
        for row in summarize([r for r in drows if r["budget"] == main_it], [r for r in dr1 if r["budget"] == main_it]):
            print(f"{row[0]:<6} {row[2]:<20} {str(row[3]):<10} {row[1]:>5} {row[5]:>3}  {row[8]:>10}  {row[12]:>8}  {row[13]:>8}  {row[11]:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
