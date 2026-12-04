#!/usr/bin/env bash
# Build the patched amica17 Fortran reference binary.
#
# The patched source fixes three upstream amica17 bugs:
#   1. amica17.f90:1465 (non-MKL path) uses (rho-0.0) instead of (rho-1.0).
#      We always compile with -DMKL and provide MKL stubs for vdLn/vdExp.
#   2. The OMP reduction guard at amica17.f90:1639-1658 unconditionally
#      accesses thread-local arrays that are only allocated when do_newton
#      or dorho. The patched version wraps each block in the right `if`.
#   3. The fix_init init branch (~L812) left comp_list uninitialized, so the
#      following get_unmixing_matrices segfaulted under fix_init=1 (the mode
#      our runner always uses). Now sets comp_list(i,h)=(h-1)*nw+i there.
#
# Tested toolchains:
#   - Compute Canada fir / Narval (gcc/12.3 + openmpi/4.1.5 + flexiblas/3.3.1)
#   - Ubuntu 22.04 (gfortran-11 + libopenmpi-dev + libopenblas-dev)
#   - Docker via ./Dockerfile
#
# Usage:
#   ./build.sh                                # default: -O3 -march=native -> ./amica17
#   ./build.sh --opt-level O2                 # baseline -O2 build for A/B comparison
#   OPT_FLAGS="-O2" OUT_BIN=amica17_o2 ./build.sh
#   BLAS=openblas ./build.sh
#
# Requirements (Ubuntu/Debian):
#   sudo apt-get install gfortran libopenmpi-dev libopenblas-dev
#
# Requirements (macOS via Homebrew):
#   brew install gcc open-mpi openblas
#   (use gfortran from the gcc formula)

set -euo pipefail

cd "$(dirname "$0")"

OPT_FLAGS="${OPT_FLAGS:--O3 -march=native}"
OUT_BIN="${OUT_BIN:-amica17}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --opt-level)
      shift
      case "${1:-}" in
        O2|-O2) OPT_FLAGS="-O2" ;;
        O3|-O3) OPT_FLAGS="-O3 -march=native" ;;
        *) echo "Unknown --opt-level '${1:-}' (use O2 or O3)" >&2; exit 1 ;;
      esac
      ;;
    --out)
      shift
      OUT_BIN="${1:?--out requires a path}"
      ;;
    -h|--help)
      echo "Usage: $0 [--opt-level O2|O3] [--out PATH]"
      echo "Env:   OPT_FLAGS (default: '-O3 -march=native'), BLAS (flexiblas|openblas), FC (mpifort), OUT_BIN (amica17)"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
  shift
done

BLAS="${BLAS:-flexiblas}"
case "$BLAS" in
  flexiblas) BLAS_LIB="-lflexiblas" ;;
  openblas)  BLAS_LIB="-lopenblas"  ;;
  *)         echo "Unknown BLAS=$BLAS (use flexiblas or openblas)" >&2; exit 1 ;;
esac

FC="${FC:-mpifort}"
FFLAGS="-cpp -DMKL ${OPT_FLAGS} -fopenmp -ffree-line-length-none -fallow-argument-mismatch"

echo "[build] FC=$FC | BLAS=$BLAS | OPT_FLAGS='$OPT_FLAGS' | OUT_BIN=$OUT_BIN"
echo "[build] FFLAGS='$FFLAGS'"

echo "[build] Compiling funmod2"
$FC $FFLAGS -c funmod2.f90 -o funmod2.o

echo "[build] Compiling MKL stubs"
$FC $FFLAGS -c mkl_stubs.f90 -o mkl_stubs.o

echo "[build] Compiling amica17 (patched)"
$FC $FFLAGS -I. -c amica17_patched.f90 -o amica17_p.o

echo "[build] Linking with $BLAS"
$FC ${OPT_FLAGS} -fopenmp funmod2.o mkl_stubs.o amica17_p.o $BLAS_LIB -o "$OUT_BIN"

rm -f funmod2.o mkl_stubs.o amica17_p.o funmod2.mod mkl_vml.mod

if command -v sha256sum >/dev/null 2>&1; then
  SHA="$(sha256sum "$OUT_BIN" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  SHA="$(shasum -a 256 "$OUT_BIN" | awk '{print $1}')"
else
  SHA="unavailable"
fi

echo "[build] OK -> $(pwd)/$OUT_BIN (sha256: $SHA)"
