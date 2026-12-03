#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-keyavatar}"
PYTHON_VERSION="${PYTHON_VERSION:-3.9}"
CREATE_ENV="${CREATE_ENV:-1}"

if [[ "${CREATE_ENV}" == "1" ]]; then
  conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
fi

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

conda install -y \
  pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 \
  -c pytorch -c nvidia

conda install -y -c fvcore -c iopath -c conda-forge fvcore iopath
conda install -y -c bottler nvidiacub
conda install -y pytorch3d==0.7.4 -c pytorch3d

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r "${ROOT}/requirements.txt"

python -m pip install "${ROOT}/submodules/nvdiffrast"

echo "[DONE] KeyAvatar environment is ready: ${ENV_NAME}"
