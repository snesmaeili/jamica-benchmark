"""Adapter for Fortran AMICA 1.7, including multi-model and rejection output."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

from conf.paths import fortran_binary

from .base import AmicaAdapter

FORTRAN_BINARY = fortran_binary()
FORTRAN_WORKDIR = Path(os.environ.get("AMICA_FORTRAN_WORKDIR", "/tmp/amica_parity"))


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FortranAdapter(AmicaAdapter):
    def __init__(self, binary_path=None, expected_sha256: str | None = None):
        configured = (
            binary_path
            or os.environ.get("AMICA17_BIN")
            or os.environ.get("AMICA_FORTRAN_BIN")
        )
        raw_path = Path(configured) if configured else FORTRAN_BINARY
        if not raw_path.exists() and len(raw_path.parts) == 1:
            resolved = shutil.which(str(raw_path))
            if resolved:
                raw_path = Path(resolved)
        self._binary = raw_path
        self._available = self._binary.exists()
        self._expected_sha256 = expected_sha256
        self._sha256 = file_sha256(self._binary) if self._available else None

    @property
    def name(self) -> str:
        return "fortran-amica-1.7"

    @property
    def available(self) -> bool:
        return self._available

    @property
    def sha256(self) -> str | None:
        return self._sha256

    def _verify_binary_sha(self) -> str:
        if not self._available or self._sha256 is None:
            raise FileNotFoundError(f"Fortran binary unavailable: {self._binary}")
        expected = (
            self._expected_sha256
            if self._expected_sha256 is not None
            else os.environ.get("AMICA17_SHA_EXPECTED", "")
        )
        expected = expected.strip().lower()
        if not expected:
            return self._sha256
        if len(expected) < 16:
            raise RuntimeError(
                f"AMICA17_SHA_EXPECTED too short ({expected!r}; "
                "provide full 64-hex SHA-256 or >=16 hex prefix)"
            )
        actual = self._sha256.lower()
        if not (actual == expected or actual.startswith(expected)):
            raise RuntimeError(
                f"Fortran binary sha256 mismatch: got {actual}, expected {expected} "
                f"(binary: {self._binary})"
            )
        return self._sha256

    def _build_command(self, param_path: Path) -> list[str]:
        mpirun = os.environ.get("MPIRUN_BIN", "mpirun").strip()
        if mpirun and mpirun.lower() != "none":
            return [mpirun, "-np", "1", str(self._binary), str(param_path)]
        return [str(self._binary), str(param_path)]

    def run(
        self,
        data,
        params,
        n_iters,
        shared_sphere=None,
        shared_mean=None,
    ):
        if not self._available:
            return None
        binary_sha = self._verify_binary_sha()
        n_channels, n_samples = data.shape
        n_components = int(params.get("pcakeep") or n_channels)
        n_models = int(params.get("num_models", 1))
        use_dble = bool(params.get("dble_data", True))
        threads = int(params.get("threads", 1))
        workdir = FORTRAN_WORKDIR / uuid.uuid4().hex[:10]
        workdir.mkdir(parents=True, exist_ok=False)
        outdir = workdir / "out"
        # AMICA 1.7 creates ``outdir`` itself and aborts if it already exists.
        # Only its parent work directory may be prepared by the adapter.
        try:
            fdt_path = workdir / "data.fdt"
            if use_dble:
                np.ascontiguousarray(data.T, dtype=np.float64).tofile(fdt_path)
            else:
                np.ascontiguousarray(data.T, dtype=np.float32).tofile(fdt_path)
            param_path = workdir / "run.param"
            self._write_param_file(
                param_path,
                fdt_path,
                outdir,
                n_channels,
                n_samples,
                n_components,
                params,
                n_iters,
            )
            environment = os.environ.copy()
            for var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "FLEXIBLAS_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                environment[var] = str(threads)
            environment["OMP_STACKSIZE"] = "512M"
            cmd = self._build_command(param_path)
            started = time.perf_counter()
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=int(params.get("timeout_seconds", 1200)),
                env=environment,
                check=False,
            )
            elapsed = time.perf_counter() - started
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Fortran AMICA exited {completed.returncode}: "
                    f"{completed.stderr[-1000:]}"
                )
            ll_raw = self._read_float(outdir / "LL", (int(n_iters),))
            ll_history = ll_raw[np.isfinite(ll_raw) & (ll_raw != 0.0)]
            if not ll_history.size:
                raise RuntimeError("no finite likelihood values in Fortran LL output")

            k = int(params["num_mix"])
            w_raw = self._read_float(outdir / "W", (n_components, n_components, n_models))
            w_models = np.transpose(w_raw, (2, 0, 1))
            c_models = self._read_float(outdir / "c", (n_components, n_models)).T
            gm = self._read_float(outdir / "gm", (n_models,))
            comp_list = self._read_int(
                outdir / "comp_list", (n_components, n_models)
            ) - 1
            if np.any(comp_list < 0):
                raise ValueError("invalid zero or negative component index")
            n_global = int(comp_list.max()) + 1
            a_global = self._read_float(outdir / "A", (n_components, n_global))
            global_density = {
                "alpha": self._read_float(outdir / "alpha", (k, n_global)),
                "mu": self._read_float(outdir / "mu", (k, n_global)),
                "beta": self._read_float(outdir / "sbeta", (k, n_global)),
                "rho": self._read_float(outdir / "rho", (k, n_global)),
            }
            a_models = np.stack(
                [a_global[:, comp_list[:, model]] for model in range(n_models)]
            )
            density_models = {
                name: np.stack(
                    [values[:, comp_list[:, model]] for model in range(n_models)]
                )
                for name, values in global_density.items()
            }
            sphere_full = self._read_float(
                outdir / "S", (n_channels, n_channels)
            )
            sphere = sphere_full[:n_components, :]
            mean = self._read_float(outdir / "mean", (n_channels,))

            model_posteriors, sample_mask = self._read_posteriors(
                outdir / "LLt", n_samples, n_models
            )
            single = n_models == 1
            n_iter = len(ll_history)
            return {
                "W": w_models[0] if single else w_models,
                "A": a_models[0] if single else a_models,
                "alpha": density_models["alpha"][0] if single else density_models["alpha"],
                "mu": density_models["mu"][0] if single else density_models["mu"],
                "beta": density_models["beta"][0] if single else density_models["beta"],
                "rho": density_models["rho"][0] if single else density_models["rho"],
                "c": c_models[0] if single else c_models,
                "ll_history": np.asarray(ll_history),
                "sphere": sphere,
                "sphere_full": sphere_full,
                "mean": mean,
                "elapsed": elapsed,
                "ms_per_iter": 1000.0 * elapsed / max(n_iter, 1),
                "n_iter": n_iter,
                "gm": gm,
                "model_posteriors": model_posteriors,
                "sample_mask": sample_mask if params.get("do_reject") else None,
                "n_rejected": int(np.sum(~sample_mask)),
                "comp_list": comp_list,
                "fortran_bin": str(self._binary.resolve()),
                "fortran_sha256": binary_sha,
                "fortran_command": cmd,
                "dble_data": use_dble,
            }
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @staticmethod
    def _write_param_file(
        path,
        fdt_path,
        outdir,
        n_channels,
        n_samples,
        n_components,
        params,
        n_iters,
    ):
        # Format min_grad_norm for Fortran read(tmparg,'(f15.12)') and
        # minlrate for read(tmparg,'(e15.3)').
        min_grad_norm = f"{float(params.get('min_grad_norm', 1e-7)):.10f}"
        minlrate = f"{float(params.get('minlrate', 1e-8)):.6e}"
        lratefact = float(params.get("lratefact", 0.5))
        rholratefact = float(params.get("rholratefact", 0.5))
        sphere_type = str(params.get("sphere_type", "zca")).lower()
        do_approx_sphere = 1 if sphere_type == "zca" else 0
        dble_data = 1 if params.get("dble_data", True) else 0
        block_size = int(params.get("block_size", 256))
        threads = int(params.get("threads", 1))
        path.write_text(
            f"""files {fdt_path}
outdir {outdir}
num_models {int(params.get('num_models', 1))}
num_mix_comps {int(params['num_mix'])}
pdftype {int(params.get('pdftype', 0))}
data_dim {n_channels}
field_dim {n_samples}
num_samples 1
field_blocksize 1
pcakeep {n_components}
max_threads {threads}
do_opt_block 0
block_size {block_size}
max_iter {int(n_iters)}
writestep 1
dble_data {dble_data}
lrate {params['lrate']}
use_grad_norm {1 if params.get('use_grad_norm', False) else 0}
use_min_dll {1 if params.get('use_min_dll', False) else 0}
min_grad_norm {min_grad_norm}
min_dll {params['min_dll']}
do_approx_sphere {do_approx_sphere}
do_reject {1 if params.get('do_reject', False) else 0}
rejsig {params.get('rejsig', 3.0)}
rejstart {int(params.get('rejstart', 2))}
rejint {int(params.get('rejint', 3))}
numrej {int(params.get('numrej', 5))}
do_newton {1 if params.get('do_newton', True) else 0}
newt_start {int(params['newt_start'])}
minlrate {minlrate}
lratefact {lratefact}
rholrate {params['rholrate']}
rho0 {params['rho0']}
minrho {params['minrho']}
maxrho {params['maxrho']}
rholratefact {rholratefact}
newt_ramp {int(params['newt_ramp'])}
newtrate {params['newtrate']}
max_decs {int(params['max_decs'])}
update_A 1
update_c 1
update_gm 1
update_alpha 1
update_mu 1
update_beta 1
do_rho 1
invsigmax {params['invsigmax']}
invsigmin {params['invsigmin']}
do_mean 1
do_sphere 1
doPCA 1
doscaling {1 if params['doscaling'] else 0}
scalestep 1
fix_init {1 if params.get('fix_init', True) else 0}
share_comps 0
write_LLt 1
""",
            encoding="utf-8",
        )

    @staticmethod
    def _read_float(path, shape):
        if not path.exists():
            raise FileNotFoundError(path)
        raw = np.fromfile(str(path), dtype=np.float64)
        expected = int(np.prod(shape))
        if raw.size != expected:
            raise ValueError(f"{path} has {raw.size} values; expected {expected}")
        return raw.reshape(shape, order="F")

    @staticmethod
    def _read_int(path, shape):
        if not path.exists():
            raise FileNotFoundError(path)
        expected = int(np.prod(shape))
        raw = np.fromfile(str(path), dtype=np.int32, count=expected)
        if raw.size != expected:
            raise ValueError(f"{path} has {raw.size} integers; expected {expected}")
        return raw.reshape(shape, order="F")

    @staticmethod
    def _read_posteriors(path, n_samples, n_models):
        if not path.exists():
            raise FileNotFoundError(path)
        raw = np.fromfile(str(path), dtype=np.float64)
        expected = int(n_samples * (n_models + 1))
        if raw.size != expected:
            raise ValueError(f"{path} has {raw.size} values; expected {expected}")
        rows = raw.reshape(n_samples, n_models + 1)
        model_log_joint = rows[:, :n_models]
        sample_mask = ~np.all(model_log_joint == 0.0, axis=1)
        posterior = np.full((n_models, n_samples), np.nan)
        valid = model_log_joint[sample_mask]
        if valid.size:
            valid = valid - valid.max(axis=1, keepdims=True)
            probabilities = np.exp(valid)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            posterior[:, sample_mask] = probabilities.T
        return posterior, sample_mask
