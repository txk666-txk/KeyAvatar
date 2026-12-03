<h1 align="center">KeyAvatar</h1>

<h3 align="center">Recoverable Identity Protection for Animatable Digital Humans</h3>

<p align="center">
  This repository contains the official implementation of <em>KeyAvatar: Recoverable Identity Protection for Animatable Digital Humans</em>, accepted at <strong>AAAI-27</strong> (2027).
</p>

<p align="center">
  <strong>Identity anonymization · Key-conditioned recovery · Animation preservation</strong>
</p>

<p align="center">
  <a href="#visual-demos">Visual demos</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#paper-results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#reproduction">Reproduction</a>
</p>

## Visual demos

KeyAvatar produces an anonymized public avatar and supports identity recovery (decryption) using the matched authorization key. Each row shows four outputs under the **same facial expression, head pose, and camera control**, allowing direct comparison of identity changes and animation consistency.

<p align="center">
  <img src="assets/demo/304_to_253.gif" alt="Source avatar, anonymized public avatar, matched-key recovery and unmatched-key output for subject 304" width="100%">
  <br>
  <sub>Subject 304 → surrogate 253</sub>
</p>

<p align="center">
  <img src="assets/demo/264_to_460.gif" alt="Identity anonymization and matched-key recovery for subject 264" width="100%">
  <br>
  <sub>Subject 264 → surrogate 460</sub>
</p>

<details>
<summary>Additional animated example (104 → 074)</summary>

<p align="center">
  <img src="assets/demo/104_to_074.gif" alt="KeyAvatar visual demo for subject 104 and surrogate 074" width="100%">
</p>

</details>

From left to right, the four outputs are:

- **Source avatar (A)** — the original animatable digital human.
- **Public avatar (C)** — the anonymized identity guided toward a surrogate.
- **Matched-key recovery (Â)** — recovery of the source identity and appearance using the learned authorization key.
- **Unmatched-key output (W)** — the result with a different key, illustrating empirical separation from the source identity.

The GIFs are excerpts from actual paper experiment video sequences, with labels added for comparison.

## Overview

**KeyAvatar** is a recoverable identity protection method for animatable 3D digital humans. It operates on an already reconstructed avatar using a frozen MeGA/FLAME representation, and learns a pair-specific protection module that changes the public identity while retaining the animation interface.

The method combines:

- **Surrogate-guided identity protection**, using a frozen face recognizer to guide the public avatar away from the source identity and toward a surrogate identity.
- **Key-conditioned reversible appearance coupling**, driven by a learned 512-dimensional authorization vector.
- **Public-only appearance and visible geometry adaptation**, for identity separation while preserving expression and pose controls.

The recovery pathway uses the source geometry and the matched authorization vector. The supported setting assumes a trusted server manages that pathway and provides recovery for authenticated owners. A different surrogate requires optimization of a new source–surrogate pair.

```mermaid
flowchart LR
    A[Pretrained source avatar] --> P[KeyAvatar protection module]
    B[Surrogate identity] --> P
    D[Expression, pose and camera] --> P
    P --> C[Public anonymized avatar]
    P --> R[Matched-key recovery]
    P --> W[Unmatched-key output]
    K[Matched authorization key] --> R
    U[Unmatched key] --> W
```

## Paper results

The paper evaluates 45 independently optimized source–surrogate pairs involving nine NeRSemble identities. The mean FaceNet cosine similarities to the source identity are:

- Public avatar **0.352**
- Matched-key recovery **0.988**
- Unmatched-key output **−0.275**

Matched-key recovery achieves **0.0173 LPIPS**. In the reported evaluation, all 1,000 protocol-sampled unseen unmatched keys fall below the source verification threshold of 0.60. These results characterize the evaluated model and key-sampling protocol.

## Installation

The experiments use Linux, Python 3.9, PyTorch 2.0.1 with CUDA 11.8, PyTorch3D 0.7.4, and nvdiffrast 0.3.0. An NVIDIA GPU and a compatible CUDA driver/toolchain are needed. The paper experiments use a single RTX 4090.

```bash
git clone https://github.com/txk666-txk/KeyAvatar.git
cd KeyAvatar
bash create_env.sh
conda activate keyavatar
```

The environment script installs the CUDA-dependent libraries, the packages in `requirements.txt`, and the local renderer extension.

## Data and model weights

The release contains training and evaluation code, the main experiment configuration, the pair lists, target reference views, and demo GIFs. Prepare the datasets, FLAME assets, pretrained avatars and identity-recognition weights separately.

- NeRSemble dataset and MeGA-compatible preprocessing — [NeRSemble](https://tobias-kirschstein.github.io/nersemble/) and [MeGA](https://github.com/conallwang/MeGA).
- Pretrained avatar checkpoints — use the [MeGA](https://github.com/conallwang/MeGA) pretrained resources or train avatars using its pipeline. Upstream provides preprocessed data for the nine identities and a pretrained model for subject 306. Other avatar checkpoints must be prepared separately.
- FLAME and mesh assets — [FLAME](https://flame.is.tue.mpg.de/) and the MeGA asset preparation instructions.
- FaceNet-VGGFace2 (required) — [Download checkpoint](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt).
- Optional cross-recognizer weights — [InsightFace](https://github.com/deepinsight/insightface) and [AdaFace](https://github.com/mk-minchul/AdaFace).

Use the MeGA-compatible preprocessed data format, including camera transforms, RGB images, depth, face parsing and FLAME parameters.

The default resource locations are `data/` and `models/`. To keep resources elsewhere, set:

```bash
export KEYAVATAR_DATA_ROOT=/path/to/data
export KEYAVATAR_MODEL_ROOT=/path/to/models
```

See [data layout](data/README.md) for the required directory structure and [model weights](models/README.md) for the recognizer checkpoint names.

## Reproduction

### 1. Check resources

```bash
python scripts/check_release_resources.py
```

This checks resources for the full 45-pair experiment list. To check a single pair, specify a custom pair file:

```bash
printf '104 218\n' > /tmp/keyavatar_pair.txt
python scripts/check_release_resources.py --pairs-file /tmp/keyavatar_pair.txt
```

### 2. Prepare the surrogate teacher sequence

The teacher sequence renders the surrogate avatar under the source animation controls. Generate it if the pre-rendered sequence is unavailable:

```bash
python scripts/render_teacher_sequence.py \
  --source-id 104 \
  --target-id 218
```

### 3. Train KeyAvatar for one pair

```bash
CUDA_VISIBLE_DEVICES=0 \
SOURCE_ID=104 \
TARGET_ID=218 \
bash scripts/run_keyavatar_pair.sh
```

The main configuration is [`configs/keyavatar.yaml`](configs/keyavatar.yaml). It uses 10,000 optimization steps, batch size 3 and FP16 automatic mixed precision. The default experiment directory is `workspace/keyavatar_104_to_218/`. Set `WORKSPACE=/path/to/workspace` to change it. Adding `RENDER_TEACHER=1` to the launcher renders the teacher sequence automatically before training.

### 4. Evaluate the trained pair

```bash
CUDA_VISIBLE_DEVICES=0 python eval_crypto.py \
  --config_path configs/keyavatar.yaml \
  --workspace workspace \
  --version keyavatar_104_to_218 \
  --source_id 104 \
  --target_id 218
```

The evaluation defaults to `checkpoint_latest.pth`. It writes per-frame metrics, a summary and comparison renders to `workspace/keyavatar_104_to_218/eval_results/`.

For evaluation with the optional cross-recognizer weights, append `--id-nets facenet_vggface2,arcface_insightface,adaface_ir50` to the command.

### 5. Reproduce all main experiment pairs

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_keyavatar_pairs.sh
```

The default pair list is [`scripts/main_pairs_45.txt`](scripts/main_pairs_45.txt). The six-subject 30-pair subset can be run with:

```bash
CUDA_VISIBLE_DEVICES=0 \
PAIRS_FILE=scripts/main_pairs_30.txt \
bash scripts/run_keyavatar_pairs.sh
```

To run the main robustness evaluation across all pairs:

```bash
python scripts/eval_crypto_robustness.py \
  --pairs-file scripts/main_pairs_45.txt \
  --workspace workspace
```

## Repository structure

```text
KeyAvatar/
├── assets/demo/          Animated identity-protection demonstrations
├── configs/              Main experiment configuration
├── data/                 External resource layout instructions
├── dataset/              NeRSemble dataset and camera loaders
├── eval/                 Recognition evaluation utilities
├── keyavatar_core/       Key, appearance, geometry and loss helpers
├── models/               External recognizer weight instructions
├── networks/             Avatar rendering and protection model components
├── scripts/              Resource checks, teacher rendering and pair launchers
├── submodules/           nvdiffrast renderer extension
├── targets/              Reference identity views
├── train.py              Training entry point
├── joint_trainer.py      KeyAvatar training and rendering orchestration
└── eval_crypto.py        Evaluation entry point
```

## Acknowledgments

This work was supported by the National Natural Science Foundation of China (No.62602164 and No.62471167), the Zhejiang Provincial Natural Science Foundation of China (No.LQN26F020057) and the Joint Research Project of the Yangtze River Delta Science and Technology Innovation Community (No.2025CSJGG01900).

This implementation builds on [MeGA](https://github.com/conallwang/MeGA), [FLAME](https://flame.is.tue.mpg.de/), [NeRSemble](https://tobias-kirschstein.github.io/nersemble/), [facenet-pytorch](https://github.com/timesler/facenet-pytorch), and [nvdiffrast](https://github.com/NVlabs/nvdiffrast). Please refer to the upstream projects for their resource access and license terms.
