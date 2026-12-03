# External data and avatar checkpoints

The default dataset root is this `data/` directory. You can instead set `KEYAVATAR_DATA_ROOT` to an external directory with the same structure. Dataset files, avatar checkpoints and generated teacher sequences are ignored by Git.

## Expected layout

For each identity in the selected experiment list, prepare the following resources:

```text
data/
├── nersemble/
│   └── <id>/
│       ├── UNION10_<id>_EMO1234EXP234589_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine/
│       │   ├── transforms_train.json
│       │   ├── transforms_val.json
│       │   ├── images/
│       │   ├── depths/
│       │   ├── parsing/
│       │   └── flame_param/
│       └── <id>_EMO-1_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine/
│           └── flame_param/00000.npz
├── mega_output/
│   └── <id>/train_<id>_b16_MeGA/
│       ├── checkpoint_latest.pth
│       ├── flame_params.npz
│       └── params.yaml
├── face-data/
│   ├── unwrap_uv_idx_v_idx.npy
│   ├── unwrap_uv_idx_bw.npy
│   ├── flame/
│   │   ├── lower_neck_bottom_face_idcs.npy
│   │   └── FLAME_masks_mouth.pkl
│   └── flame2023/
│       ├── landmark_embedding_with_eyes.npy
│       └── flame2023.pkl
└── teacher_seq/
    └── <source>_to_<target>/
        ├── renders/
        ├── rastmasks/
        └── render_manifest.json
```

Keep the three-digit identity IDs, including leading zeros (for example, `074`). The nine identities used in the main pair list are `074`, `104`, `218`, `253`, `264`, `302`, `304`, `306`, and `460`.

## Resource preparation

- Obtain the data from the [NeRSemble project](https://tobias-kirschstein.github.io/nersemble/) and follow the [MeGA](https://github.com/conallwang/MeGA) preprocessing conventions. MeGA provides [subject 306 data and a pretrained model](https://drive.google.com/drive/folders/1R7fNJnWu6ZSqbIvpUWbAUfb5qdq2a8sp?usp=sharing) and [preprocessed data for eight additional subjects](https://drive.google.com/drive/folders/1N7pzrTtwBKQ033SZG5kukpFvT2RqoLXg?usp=sharing).
- Prepare the pretrained MeGA checkpoints and accompanying FLAME parameters and configuration for each required source and target avatar. For identities without available checkpoints, train the avatars using MeGA.
- Obtain the authorized [FLAME](https://flame.is.tue.mpg.de/) model and the face assets used by MeGA.
- Generate pair-specific teacher sequences using `scripts/render_teacher_sequence.py` from the repository root, with `--source-id` and `--target-id`. The default renders the training split with all cameras and source pose.
- Place recognition checkpoints under the directory specified in [models/README.md](../models/README.md).

Run `python scripts/check_release_resources.py` from the repository root after preparing the resources. Use `--require-teacher` to additionally require pre-rendered teacher sequences, or `--pairs-file` to restrict the check to a specific experiment list.
