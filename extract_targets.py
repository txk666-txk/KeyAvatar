import os
import shutil
import glob
import random


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("KEYAVATAR_DATA_ROOT", PROJECT_ROOT)
DATA_ROOT = os.path.join(DATA_ROOT, "nersemble")
TARGET_IDS = ["074", "304"]
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "targets")

os.makedirs(OUTPUT_DIR, exist_ok=True)

for subject_id in TARGET_IDS:
    subj_root = os.path.join(DATA_ROOT, subject_id)


    images_dirs = glob.glob(os.path.join(subj_root, "**", "images"), recursive=True)

    if not images_dirs:
         images_dirs = glob.glob(os.path.join(subj_root, "**", "images_2"), recursive=True)

    if not images_dirs:
        print(f"No images dir found for {subject_id}")
        continue


    images_dirs.sort()
    target_dir = images_dirs[0]

    print(f"Found image dir for {subject_id}: {target_dir}")


    images = sorted(glob.glob(os.path.join(target_dir, "*.png")))
    if not images:
        images = sorted(glob.glob(os.path.join(target_dir, "*.jpg")))

    if images:
        src_img = images[0]
        dst_img = os.path.join(OUTPUT_DIR, f"{subject_id}.png")
        shutil.copy(src_img, dst_img)
        print(f"Copied {src_img} -> {dst_img}")
    else:
        print(f"No images found in {target_dir}")
