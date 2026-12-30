#!/usr/bin/env bash
# macOS only. LightGBM wheels need libomp. Preferred fix: `brew install libomp`.
# Alternative (no brew): point the venv's lib_lightgbm.dylib at the libomp that ships inside torch.
set -euo pipefail
PY="${1:-$(dirname "$0")/../.venv/bin/python}"
SP="$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"
LIB="$SP/lightgbm/lib/lib_lightgbm.dylib"
install_name_tool -add_rpath "@loader_path/../../torch/lib" "$LIB" 2>/dev/null || true
codesign --force --sign - "$LIB"
"$PY" -c "import lightgbm; print('lightgbm OK', lightgbm.__version__)"
