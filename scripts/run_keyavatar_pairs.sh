#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAIRS_FILE="${PAIRS_FILE:-${ROOT}/scripts/main_pairs_45.txt}"
CONFIG="${CONFIG:-${ROOT}/configs/keyavatar.yaml}"
WORKSPACE="${WORKSPACE:-${ROOT}/workspace}"
VERSION_PREFIX="${VERSION_PREFIX:-}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
EXTRA_CONFIG="${EXTRA_CONFIG:-{}}"
DRY_RUN_CONFIG="${DRY_RUN_CONFIG:-0}"
RENDER_TEACHER="${RENDER_TEACHER:-0}"
RENDER_TEACHER_OVERWRITE="${RENDER_TEACHER_OVERWRITE:-0}"
RENDER_TEACHER_ALL_CAMERAS="${RENDER_TEACHER_ALL_CAMERAS:-1}"
RENDER_TEACHER_NUM_FRAMES="${RENDER_TEACHER_NUM_FRAMES:--1}"
DRY_RUN_ARGS=()
if [[ "${DRY_RUN_CONFIG}" == "1" ]]; then
  DRY_RUN_ARGS=(--dry_run_config)
fi

cd "${ROOT}"

while read -r sid tid _ || [[ -n "${sid:-}" ]]; do
  [[ -z "${sid:-}" ]] && continue
  [[ "${sid:0:1}" == "#" ]] && continue
  if [[ -z "${tid:-}" ]]; then
    echo "[WARN] skip malformed line: ${sid}" >&2
    continue
  fi

  pair="${sid}_to_${tid}"
  if [[ ! -f "${CONFIG}" ]]; then
    echo "[ERROR] missing config: ${CONFIG}" >&2
    exit 1
  fi

  if [[ -n "${VERSION_PREFIX}" ]]; then
    version="${VERSION_PREFIX}_${pair}"
  else
    version="keyavatar_${pair}"
  fi

  if [[ -z "${version}" ]]; then
    version="keyavatar_${pair}"
  fi

  if [[ "${SKIP_EXISTING}" == "1" && -f "${WORKSPACE}/${version}/checkpoint_latest.pth" ]]; then
    echo "[SKIP] checkpoint exists: ${WORKSPACE}/${version}/checkpoint_latest.pth"
    continue
  fi

  echo "========== KeyAvatar ${pair} (${version}) =========="
  if [[ "${RENDER_TEACHER}" == "1" && "${DRY_RUN_CONFIG}" != "1" ]]; then
    TEACHER_ARGS=()
    if [[ "${RENDER_TEACHER_OVERWRITE}" == "1" ]]; then
      TEACHER_ARGS+=(--overwrite)
    fi
    if [[ "${RENDER_TEACHER_ALL_CAMERAS}" == "1" ]]; then
      TEACHER_ARGS+=(--all-cameras)
    else
      TEACHER_ARGS+=(--no-all-cameras)
    fi
    python scripts/render_teacher_sequence.py \
      --source-id "${sid}" \
      --target-id "${tid}" \
      --num-frames "${RENDER_TEACHER_NUM_FRAMES}" \
      "${TEACHER_ARGS[@]}"
  fi

  python train.py \
    --config_path "${CONFIG}" \
    --source_id "${sid}" \
    --target_id "${tid}" \
    --workspace "${WORKSPACE}" \
    --version "${version}" \
    --extra_config "${EXTRA_CONFIG}" \
    "${DRY_RUN_ARGS[@]}"
done < "${PAIRS_FILE}"
