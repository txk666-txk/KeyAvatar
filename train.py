import argparse
import json
import os
import sys

import yaml

parser = argparse.ArgumentParser(description="Training")
parser.add_argument("--config_path", default="./params.yaml", type=str)
parser.add_argument("--workspace", type=str, required=True)
parser.add_argument("--version", type=str, required=True)
parser.add_argument("--extra_config", type=str, default="{}", required=False)
parser.add_argument("--source_id", type=str, default=None, help="Source identity id, e.g. 074.")
parser.add_argument("--target_id", type=str, default=None, help="Surrogate/target identity id, e.g. 218.")
parser.add_argument("--dry_run_config", action="store_true", help="Resolve and write params.yaml, then exit before training.")
parser.add_argument("--time", action="store_true")
args = parser.parse_args()

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_ROOT = os.path.join(PROJECT_ROOT, "data")


def _optional_env_path(name):
    value = os.environ.get(name, "").strip()
    return value or None


def _normalize_subject_id(value):
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    return f"{int(value):03d}" if value.isdigit() else value


def _target_views_template(tid):
    return [
        {"image_path": f"${{KEYAVATAR_ROOT}}/targets/{tid}/view_{idx:03d}.png", "target_id": tid}
        for idx in range(5)
    ]


def _apply_pair_config(cfg, source_id=None, target_id=None):
    sid = _normalize_subject_id(
        source_id or os.environ.get("KEYAVATAR_SOURCE_ID") or cfg.get("pair.source_id")
    )
    tid = _normalize_subject_id(
        target_id or os.environ.get("KEYAVATAR_TARGET_ID") or cfg.get("pair.target_id")
    )
    if not sid and not tid:
        return cfg
    if not sid or not tid:
        raise ValueError("Both source and target identity ids must be provided.")
    if sid == tid:
        raise ValueError(f"Source and target identities must differ, got {sid}.")

    pair = f"{sid}_to_{tid}"
    cfg["pair.source_id"] = sid
    cfg["pair.target_id"] = tid
    cfg["pair.name"] = pair

    cfg["data.root"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/nersemble/{sid}/"
        f"UNION10_{sid}_EMO1234EXP234589_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine"
    )
    cfg["data.canonical_flame_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/nersemble/{sid}/"
        f"{sid}_EMO-1_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine/"
        "flame_param/00000.npz"
    )
    cfg["training.pretrained_checkpoint_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/mega_output/{sid}/train_{sid}_b16_MeGA/checkpoint_latest.pth"
    )
    cfg["crypto.target_ckpt_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/mega_output/{tid}/train_{tid}_b16_MeGA/checkpoint_latest.pth"
    )
    cfg["crypto.target_flame_params_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/mega_output/{tid}/train_{tid}_b16_MeGA/flame_params.npz"
    )
    cfg["crypto.teacher_dir"] = f"${{KEYAVATAR_DATA_ROOT}}/teacher_seq/{pair}/renders"
    cfg["crypto.targets"] = _target_views_template(tid)
    cfg["crypto.mid_B_path"] = f"${{KEYAVATAR_ROOT}}/targets/{tid}/view_002.png"
    cfg["local_workspace"] = f"${{KEYAVATAR_DATA_ROOT}}/workspace/keyavatar_{pair}"
    cfg["log_file"] = f"${{KEYAVATAR_DATA_ROOT}}/workspace/keyavatar_{pair}/training.log"

    cfg["training.epochs"] = 3 if sid == "218" else 2
    if sid in {"264", "302", "460"}:
        cfg["path.project_root"] = "${KEYAVATAR_ROOT}"
        cfg["path.data_root"] = "${KEYAVATAR_DATA_ROOT}"
        cfg["gs.init_pts"] = f"${{KEYAVATAR_DATA_ROOT}}/nersemble/{sid}/init_pts_150000.npy"
        cfg["gs.pretrain"] = "${KEYAVATAR_DATA_ROOT}/mega_output/306/train_306_b8_MeGA_hair/checkpoint_latest.pth"
    else:
        cfg.pop("path.project_root", None)
        cfg.pop("path.data_root", None)
        cfg["gs.init_pts"] = None
        cfg["gs.pretrain"] = None
    return cfg


def _rewrite_path_value(value, cfg):
    """Rewrite legacy absolute paths only when they are not valid locally."""
    if not isinstance(value, str):
        return value

    data_root = os.environ.get("KEYAVATAR_DATA_ROOT") or cfg.get("path.data_root") or DEFAULT_DATA_ROOT
    model_root = os.environ.get("KEYAVATAR_MODEL_ROOT") or os.path.join(PROJECT_ROOT, "models")
    if data_root in {"${KEYAVATAR_DATA_ROOT}", "__DATA_ROOT__"}:
        data_root = DEFAULT_DATA_ROOT
    legacy_root = cfg.get("path.legacy_project_root") or _optional_env_path("KEYAVATAR_LEGACY_ROOT")
    replacements = {
        "${KEYAVATAR_ROOT}": PROJECT_ROOT,
        "__KEYAVATAR_ROOT__": PROJECT_ROOT,
        "${KEYAVATAR_DATA_ROOT}": data_root,
        "__DATA_ROOT__": data_root,
        "${KEYAVATAR_MODEL_ROOT}": model_root,
        "__MODEL_ROOT__": model_root,
        "${KEYAVATAR_SOURCE_ID}": str(cfg.get("pair.source_id", "")),
        "__SOURCE_ID__": str(cfg.get("pair.source_id", "")),
        "${KEYAVATAR_TARGET_ID}": str(cfg.get("pair.target_id", "")),
        "__TARGET_ID__": str(cfg.get("pair.target_id", "")),
        "${KEYAVATAR_PAIR}": str(cfg.get("pair.name", "")),
        "__PAIR__": str(cfg.get("pair.name", "")),
    }
    for token, repl in replacements.items():
        if token in value:
            value = value.replace(token, repl)

    if isinstance(legacy_root, str) and legacy_root and value.startswith(legacy_root + os.sep) and not os.path.exists(value):
        rel = os.path.relpath(value, legacy_root)
        candidates = [os.path.join(data_root, rel), os.path.join(PROJECT_ROOT, rel)]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        if cfg.get("path.rewrite_missing_legacy_paths", True):
            return candidates[0]
    return value


def _rewrite_paths(obj, cfg):
    if isinstance(obj, dict):
        return {k: _rewrite_paths(v, cfg) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite_paths(v, cfg) for v in obj]
    return _rewrite_path_value(obj, cfg)


with open(args.config_path, "r") as f:
    config = yaml.safe_load(f)

extra_config = json.loads(args.extra_config)
for k in extra_config.keys():
    assert k in config, k
config.update(extra_config)
config = _apply_pair_config(config, args.source_id, args.target_id)
config.setdefault("path.project_root", PROJECT_ROOT)
config.setdefault("path.data_root", os.environ.get("KEYAVATAR_DATA_ROOT", DEFAULT_DATA_ROOT))
if _optional_env_path("KEYAVATAR_LEGACY_ROOT") and not config.get("path.legacy_project_root"):
    config["path.legacy_project_root"] = _optional_env_path("KEYAVATAR_LEGACY_ROOT")
config = _rewrite_paths(config, config)
config["bald"] = bool(config.get("bald", args.config_path.split("/")[-2] in ["218"]))


config["current_epoch"] = 0

def get_dataset(logger, datatype="nersemble"):
    from torch.utils.data import DataLoader

    from dataset.nersemble import NeRSembleData

    data_dict = {"nersemble": NeRSembleData}
    assert datatype in data_dict.keys(), "Not Supported Datatype: {}".format(datatype)
    Data = data_dict[datatype]


    batch_size = config["data.per_gpu_batch_size"]
    train_set = Data(config)
    if logger:
        logger.info("number of train images: {}".format(len(train_set)))
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config["data.num_workers"],
        drop_last=False,
    )

    val_set = Data(config, split="val")
    if logger:
        logger.info("number of val images: {}".format(len(val_set)))
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config["data.num_workers"],
        drop_last=True,
    )

    return train_loader, val_loader, train_set.radius, train_set.load_all_flame_params()


def resolve_datatype(config_path, config):
    """Resolve dataset type robustly for both configs/* and workspace/* config paths."""
    data_dict = {"nersemble"}


    dt = config.get("datatype", None)
    if isinstance(dt, str) and dt in data_dict:
        return dt


    parts = os.path.normpath(config_path).split(os.sep)
    for p in reversed(parts):
        if p in data_dict:
            return p


    data_root = str(config.get("data.root", "")).lower()
    if "nersemble" in data_root:
        return "nersemble"


    return "nersemble"


def train():
    import torch
    from torch.utils.tensorboard import SummaryWriter

    from joint_trainer import JointTrainer
    from utils import seed_everything

    torch.cuda.set_device(0)
    seed_everything(42)


    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


    logger = None
    import logging


    config["log_file"] = os.path.join(args.workspace, args.version, "training.log")
    logger = logging.getLogger("MeGA")
    file_handler = logging.FileHandler(config["log_file"])
    stream_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter("[%(asctime)s %(filename)s] %(message)s")
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.handlers = [file_handler, stream_handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    logger.info("Training config: {}".format(config))


    config["tb_writer"] = SummaryWriter(log_dir=config["local_workspace"])
    config["logger"] = logger


    config["datatype"] = resolve_datatype(args.config_path, config)
    logger.info("Resolved datatype: {}".format(config["datatype"]))
    train_loader, val_loader, radius, all_flame_params = get_dataset(logger, config["datatype"])

    if config.get("pipe.neutral_hair", False):
        raise ValueError("KeyAvatar reproducible release only supports the crypto mainline, not MeGA hair pretraining.")
    trainer = JointTrainer(config, logger, radius, all_flame_params=all_flame_params)
    trainer.train(train_loader, val_loader, show_time=args.time)


def main():
    workspace = os.path.join(args.workspace, args.version)
    config["local_workspace"] = workspace
    config["log_file"] = os.path.join(workspace, "training.log")

    if not os.path.exists(workspace):
        os.makedirs(workspace)
    with open(os.path.join(workspace, "params.yaml"), "w") as f:
        yaml.safe_dump(config, f, sort_keys=True)
    if args.dry_run_config:
        print(os.path.join(workspace, "params.yaml"))
        return


    train()


if __name__ == "__main__":
    main()
