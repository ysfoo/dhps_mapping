#!/usr/bin/env bash
# Build fst_cov_fun (f2py) and install the st_cov_fun package into the active env.
# Usage: mamba activate dhps_mapping && bash envs/st_cov_fun/install.sh
# Requires gfortran and setuptools<60 (numpy.distutils).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
cp "$HERE/fst_cov_fun.f" "$BUILD/"
(cd "$BUILD" && f2py -c -m fst_cov_fun fst_cov_fun.f > build.log 2>&1) || { cat "$BUILD/build.log"; exit 1; }
rm -rf "$SITE/st_cov_fun"
mkdir -p "$SITE/st_cov_fun"
cp "$HERE"/st_cov_fun/*.py "$BUILD"/fst_cov_fun*.so "$SITE/st_cov_fun/"
python -c 'import st_cov_fun; print("installed", st_cov_fun.__file__)'
