"""check_env.py: install specs + installed==intended verification against pins.toml.

Hermetic — installed distributions are faked, no venv/network. Pure stdlib
(tomllib on 3.11+), so it does not touch the AMICA compute path.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_check_env():
    path = REPO / "benchmark" / "cc_benchmark" / "check_env.py"
    spec = importlib.util.spec_from_file_location("check_env", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PINS = REPO / "benchmark" / "cc_benchmark" / "pins.toml"


class _FakeDist:
    def __init__(self, name, version, url=None, commit=None):
        self.version = version
        self.metadata = {"Name": name}
        self._url = url
        self._commit = commit

    def read_text(self, filename):
        if filename == "direct_url.json" and self._url:
            info = {"url": self._url}
            if self._commit:
                info["vcs_info"] = {"vcs": "git", "commit_id": self._commit}
            return json.dumps(info)
        return None


def test_canon_url_normalizes():
    ce = load_check_env()
    a = ce.canon_url("git+https://github.com/Owner/Repo.git@abc123")
    b = ce.canon_url("https://github.com/owner/repo/")
    assert a == b == "https://github.com/owner/repo"


def test_canon_url_preserves_ssh_user_at_host():
    ce = load_check_env()
    # the user@host '@' must survive; only a trailing @rev is stripped
    assert ce.canon_url("ssh://git@github.com/owner/repo.git@deadbeef") == \
        "ssh://git@github.com/owner/repo"
    assert ce.canon_url("git@github.com:owner/repo.git") == "git@github.com:owner/repo"


def test_specs_version_pins_and_git_pins(capsys):
    ce = load_check_env()
    # competitors are PyPI version pins -> `name==version`
    assert ce.cmd_specs(ce.load_venv(PINS, "competitors")) == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "pyamica==0.3.0", "amica-python==0.1.2",
    ]
    # pamica is a git commit pin -> `git+url@commit` (latest main d2edec8)
    assert ce.cmd_specs(ce.load_venv(PINS, "pamica")) == 0
    assert capsys.readouterr().out.strip() == \
        "git+https://github.com/sccn/pAMICA.git@d2edec8af67bc3a2285e43efe7ca33f04b096ada"
    # fir jamica is a git commit pin (install = "git") -> `git+url@commit` (0820572)
    assert ce.cmd_specs(ce.load_venv(PINS, "fir")) == 0
    assert capsys.readouterr().out.strip() == \
        "git+https://github.com/snesmaeili/jamica.git@08205729a8cddd27d8b2d010668cc8ca2bcbc769"
    # neuromechanist is a git commit pin -> `git+url@commit`
    assert ce.cmd_specs(ce.load_venv(PINS, "neuromechanist")) == 0
    assert capsys.readouterr().out.strip() == \
        "git+https://github.com/sccn/pAMICA.git@526aa3231623490ea21ef9c45acbb50730929622"


def test_stack_specs_emits_pinned_stack(capsys):
    ce = load_check_env()
    assert ce.cmd_stack_specs(ce.load_venv(PINS, "competitors")) == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        "torch==2.12.0", "numpy==2.4.2", "scipy==1.17.0",
    ]


def test_unknown_venv_raises():
    ce = load_check_env()
    with pytest.raises(SystemExit):
        ce.load_venv(PINS, "does-not-exist")


def _patch_installed(monkeypatch, ce, dists):
    monkeypatch.setattr(ce.im, "distributions", lambda: iter(dists))


def _patch_versions(monkeypatch, ce, versions):
    def fake_version(name):
        if name in versions:
            return versions[name]
        raise ce.im.PackageNotFoundError(name)
    monkeypatch.setattr(ce.im, "version", fake_version)
    monkeypatch.setattr(ce.im, "distributions", lambda: iter([]))  # version path ignores these
    # Default: no dist has a direct_url (plain wheels). R1 tests override this
    # with _patch_distribution to inject a git install.
    def _no_dist(name):
        raise ce.im.PackageNotFoundError(name)
    monkeypatch.setattr(ce.im, "distribution", _no_dist)


def test_verify_version_pin_ok_including_local_suffix(monkeypatch):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "competitors")
    # the +computecanada local segment must still match the pinned base version
    _patch_versions(monkeypatch, ce, {"pyamica": "0.3.0", "amica-python": "0.1.2+computecanada"})
    assert ce.cmd_verify(venv) == 0


def test_verify_version_pin_mismatch(monkeypatch, capsys):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "competitors")
    _patch_versions(monkeypatch, ce, {"pyamica": "0.4.0", "amica-python": "0.1.2"})
    assert ce.cmd_verify(venv) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_verify_version_pin_missing(monkeypatch, capsys):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "competitors")
    _patch_versions(monkeypatch, ce, {"pyamica": "0.3.0"})  # amica-python absent
    assert ce.cmd_verify(venv) == 1
    assert "MISSING" in capsys.readouterr().out


def _patch_distribution(monkeypatch, ce, mapping):
    def fake_distribution(name):
        if name in mapping:
            return mapping[name]
        raise ce.im.PackageNotFoundError(name)
    monkeypatch.setattr(ce.im, "distribution", fake_distribution)


def test_version_pin_rejects_wrong_commit_git_install(monkeypatch, capsys):
    """A version matches, but the dist was installed from git at the WRONG commit
    — must be rejected, not blessed."""
    ce = load_check_env()
    venv = ce.load_venv(PINS, "competitors")
    _patch_versions(monkeypatch, ce, {"pyamica": "0.3.0", "amica-python": "0.1.2"})
    _patch_distribution(monkeypatch, ce, {
        # amica-python 0.1.2 installed from git at a different commit than pinned
        "amica-python": _FakeDist("amica-python", "0.1.2",
                                  "git+https://github.com/scott-huberty/amica-python.git",
                                  "cad98a6cc98782ffb6f1bff22c99b31431ee5832"),
        # pyamica: plain PyPI wheel (no direct_url) -> fine
    })
    assert ce.cmd_verify(venv) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_version_pin_accepts_matching_release_commit(monkeypatch):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "competitors")
    _patch_versions(monkeypatch, ce, {"pyamica": "0.3.0", "amica-python": "0.1.2"})
    _patch_distribution(monkeypatch, ce, {
        # installed from git at exactly the recorded commit -> OK
        "amica-python": _FakeDist("amica-python", "0.1.2",
                                  "git+https://github.com/scott-huberty/amica-python.git",
                                  "e15e15888a5f6d366c6b16b1884bd373c319c085"),
    })
    assert ce.cmd_verify(venv) == 0


def test_verify_commit_pin_ok(monkeypatch):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "neuromechanist")
    dists = [_FakeDist("pyAMICA", "0.1.dev0", "git+https://github.com/sccn/pAMICA.git",
                       "526aa3231623490ea21ef9c45acbb50730929622")]
    _patch_installed(monkeypatch, ce, dists)
    assert ce.cmd_verify(venv) == 0


def test_verify_commit_pin_fails_on_missing(monkeypatch, capsys):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "neuromechanist")
    _patch_installed(monkeypatch, ce, [])  # nothing installed / clobbered
    assert ce.cmd_verify(venv) == 1
    assert "MISSING" in capsys.readouterr().out


def test_strict_stack_drift_is_fatal(monkeypatch, capsys):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "competitors")
    _patch_versions(monkeypatch, ce, {"pyamica": "0.3.0", "amica-python": "0.1.2"})
    # torch 2.13.0 where the published lock says 2.12.0 -> FATAL in strict mode
    monkeypatch.setattr(ce, "_stack_versions", lambda: {
        "torch": "2.13.0+computecanada", "numpy": "2.4.2+computecanada",
        "scipy": "1.17.0+computecanada", "mne": "1.12.1"})
    assert ce.cmd_verify(venv, strict=True) == 1
    assert "stack drift" in capsys.readouterr().err


def test_strict_stack_match_ok_and_env_triggers_strict(monkeypatch):
    ce = load_check_env()
    venv = ce.load_venv(PINS, "competitors")
    _patch_versions(monkeypatch, ce, {"pyamica": "0.3.0", "amica-python": "0.1.2"})
    monkeypatch.setattr(ce, "_stack_versions", lambda: {
        "torch": "2.12.0+computecanada", "numpy": "2.4.2+computecanada",
        "scipy": "1.17.0+computecanada", "mne": "1.12.1"})
    assert ce.cmd_verify(venv, strict=True) == 0
    # AMICA_STRICT_STACK=1 turns strict on without the flag; drift then fails
    monkeypatch.setenv("AMICA_STRICT_STACK", "1")
    monkeypatch.setattr(ce, "_stack_versions", lambda: {"torch": "9.9.9"})
    assert ce.cmd_verify(venv) == 1


def test_strict_requires_a_committed_published_lock(monkeypatch, tmp_path, capsys):
    ce = load_check_env()
    monkeypatch.setattr(ce, "PUBLISHED_LOCKS_DIR", tmp_path)  # empty dir -> no lock
    venv = ce.load_venv(PINS, "fir")
    dists = [_FakeDist(
        "jamica", "0.3.0", "git+https://github.com/snesmaeili/jamica.git",
        "08205729a8cddd27d8b2d010668cc8ca2bcbc769",
    )]
    _patch_installed(monkeypatch, ce, dists)
    assert ce.cmd_verify(venv, strict=True) == 1
    assert "no committed published lock" in capsys.readouterr().err


def test_verify_layered_venv_prefers_first_on_sys_path(monkeypatch):
    """A .pth-layered venv shadowing an older base-venv git install must resolve
    to the first distribution yielded by importlib.metadata.distributions()."""
    ce = load_check_env()
    venv = ce.load_venv(PINS, "fir")
    dists = [
        _FakeDist(
            "jamica", "0.3.0", "https://github.com/snesmaeili/jamica.git",
            "08205729a8cddd27d8b2d010668cc8ca2bcbc769",
        ),
        _FakeDist(
            "jamica", "0.3.0", "https://github.com/snesmaeili/jamica.git",
            "0" * 40,
        ),
    ]
    _patch_installed(monkeypatch, ce, dists)
    assert ce.cmd_verify(venv) == 0


def test_pin_prints_single_field(capsys):
    ce = load_check_env()
    fir = ce.load_venv(PINS, "fir")
    assert ce.cmd_pin(fir, "jamica", "commit") == 0
    assert capsys.readouterr().out.strip() == "08205729a8cddd27d8b2d010668cc8ca2bcbc769"
    comp = ce.load_venv(PINS, "competitors")
    assert ce.cmd_pin(comp, "pyamica", "version") == 0
    assert capsys.readouterr().out.strip() == "0.3.0"


def test_pin_unknown_package_fails(capsys):
    ce = load_check_env()
    assert ce.cmd_pin(ce.load_venv(PINS, "fir"), "nope", "commit") == 1


def test_fortran_sha_from_pins(capsys):
    ce = load_check_env()
    assert ce.cmd_fortran_sha(PINS) == 0
    assert capsys.readouterr().out.strip() == \
        "a32f75f26dcd4e9d89e70482ef43dbec9a9ea51c0165712a5c843908b5d6589b"
    doc = ce._load_toml(PINS)
    assert "-O3 -march=native" in doc["fortran"]["build_flags"]


def test_every_pins_venv_pkg_has_a_pin():
    ce = load_check_env()
    doc = ce._load_toml(PINS)
    for venv in doc["venv"]:
        assert venv["packages"], venv["name"]
        for pkg in venv["packages"]:
            # each package is pinned by a PyPI version OR a full 40-char git SHA
            assert pkg.get("version") or len(pkg.get("commit", "")) == 40, \
                (venv["name"], pkg["name"])


def test_fir_published_lock_covers_all_11_stack_packages_and_catches_onnxruntime_drift(
    monkeypatch, capsys
):
    """locks/published/fir.lock.json must lock all 11 pins.toml fir stack packages
    and --strict must fail on a mismatch in newly locked packages (e.g. onnxruntime)."""
    ce = load_check_env()
    fir = ce.load_venv(PINS, "fir")
    published = json.loads((ce.PUBLISHED_LOCKS_DIR / "fir.lock.json").read_text())["stack"]

    assert set(published.keys()) == set(fir["stack"].keys())
    assert len(published) == 11
    for pkg in published:
        assert pkg in ce.STACK, f"{pkg} missing from check_env.STACK"

    dists = [_FakeDist(
        "jamica", "0.3.0", "https://github.com/snesmaeili/jamica.git",
        "08205729a8cddd27d8b2d010668cc8ca2bcbc769",
    )]
    _patch_installed(monkeypatch, ce, dists)

    base_stack = {
        "jax": "0.10.2+computecanada",
        "jaxlib": "0.10.2+computecanada",
        "numpy": "2.4.2+computecanada",
        "scipy": "1.17.0+computecanada",
        "mne": "1.12.1",
        "mne-bids": "0.19.0",
        "nibabel": "5.3.2+computecanada",
        "python-picard": "0.8.2",
        "scikit-learn": "1.8.0+computecanada",
        "mne-icalabel": "0.10.0",
        "onnxruntime": "1.23.2+computecanada",
    }
    monkeypatch.setattr(ce, "_stack_versions", lambda: dict(base_stack))
    assert ce.cmd_verify(fir, strict=True) == 0
    capsys.readouterr()

    # Drift in one of the 5 newly locked packages (onnxruntime 1.22.1 vs 1.23.2) -> FATAL
    drifted = dict(base_stack, onnxruntime="1.22.1+computecanada")
    monkeypatch.setattr(ce, "_stack_versions", lambda: drifted)
    assert ce.cmd_verify(fir, strict=True) == 1
    assert "stack drift onnxruntime 1.22.1+computecanada != published 1.23.2" in capsys.readouterr().err
