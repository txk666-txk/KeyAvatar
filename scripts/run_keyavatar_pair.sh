#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAIR="${PAIR:-}"
SOURCE_ID="${SOURCE_ID:-}"
TARGET_ID="${TARGET_ID:-}"
if [[ -n "${PAIR}" ]]; then
  SOURCE_ID="${SOURCE_ID:-${PAIR%%_to_*}}"
  TARGET_ID="${TARGET_ID:-${PAIR##*_to_}}"
fi
SOURCE_ID="${SOURCE_ID:-104}"
TARGET_ID="${TARGET_ID:-218}"
PAIR="${SOURCE_ID}_to_${TARGET_ID}"
CONFIG="${CONFIG:-${ROOT}/configs/keyavatar.yaml}"
WORKSPACE="${WORKSPACE:-${ROOT}/workspace}"
VERSION_PREFIX="${VERSION_PREFIX:-}"
VERSION="${VERSION:-}"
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

if [[ -z "${VERSION}" ]]; then
  if [[ -n "${VERSION_PREFIX}" ]]; then
    VERSION="${VERSION_PREFIX}_${PAIR}"
  else
    VERSION="keyavatar_${PAIR}"
  fi
fi

if [[ -z "${VERSION}" ]]; then
  VERSION="keyavatar_${PAIR}"
fi

cd "${ROOT}"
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
    --source-id "${SOURCE_ID}" \
    --target-id "${TARGET_ID}" \
    --num-frames "${RENDER_TEACHER_NUM_FRAMES}" \
    "${TEACHER_ARGS[@]}"
fi

python train.py \
  --config_path "${CONFIG}" \
  --source_id "${SOURCE_ID}" \
  --target_id "${TARGET_ID}" \
  --workspace "${WORKSPACE}" \
  --version "${VERSION}" \
  --extra_config "${EXTRA_CONFIG}" \
  "${DRY_RUN_ARGS[@]}"
