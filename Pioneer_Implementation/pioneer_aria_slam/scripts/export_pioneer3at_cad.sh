#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BLEND_FILE="${ROOT_DIR}/pioneer_files_CAD/pioneer3at.blend"
EXPORT_SCRIPT="${ROOT_DIR}/pioneer_aria_slam/scripts/export_pioneer3at_blend.py"
OUTPUT_DIR="${ROOT_DIR}/pioneer_aria_slam/meshes"

if ! command -v blender >/dev/null 2>&1; then
  echo "Blender is not installed or is not in PATH."
  echo "Install it with: sudo apt update && sudo apt install blender"
  exit 1
fi

if [[ ! -f "${BLEND_FILE}" ]]; then
  echo "Could not find ${BLEND_FILE}"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

blender --background "${BLEND_FILE}" \
  --python "${EXPORT_SCRIPT}" -- \
  --output-dir "${OUTPUT_DIR}" \
  --individual

echo
echo "CAD mesh exported to:"
echo "  ${OUTPUT_DIR}/pioneer3at_all.stl"
