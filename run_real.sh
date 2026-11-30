#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$root"
ros_python_path="${PYTHONPATH:-}"
source "$root/env.sh"
export PYTHONPATH="$PYTHONPATH${ros_python_path:+:$ros_python_path}"
exec "${DEX_WBC_REAL_PYTHON:-python3}" -m real_wbc.node "$@"
