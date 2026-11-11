#!/usr/bin/env bash
# Install the minimal Python 3 map_utils port into the active env.
# Usage: mamba activate dhps_mapping && bash envs/map_utils/install.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
rm -rf "$SITE/map_utils"
cp -r "$HERE/map_utils" "$SITE/map_utils"
find "$SITE/map_utils" -name __pycache__ -prune -exec rm -rf {} +
python -c 'import map_utils; print("installed", map_utils.__file__)'
