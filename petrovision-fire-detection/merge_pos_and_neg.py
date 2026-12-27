import random
import shutil
from pathlib import Path

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent
DST_DIR = BASE_DIR / "fire_only"

NEGATIVE_SOURCES = [
    ("dfire", BASE_DIR / "dfire_hard_nagatives"),
    ("kaggle", BASE_DIR / "kaggle_negatives"),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VAL_RATIO = 0.15  # 85% train, 15% val
RANDOM_SEED = 42


def merge_negatives():
    if not DST_DIR.exists():
        raise FileNotFoundError(f"Destination folder not found: {DST_DIR}")

    for split in ["train", "val"]:
        (DST_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (DST_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    random.seed(RANDOM_SEED)
    grand_total_train = 0
    grand_total_val = 0

    for prefix, src_dir in NEGATIVE_SOURCES:
        src_img_dir = src_dir / "images"
        if not src_img_dir.exists():
            print(f"[Warning] Skipping missing folder: {src_img_dir}")
            continue

        images = [
            p for p in src_img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        random.shuffle(images)

        val_count = int(len(images) * VAL_RATIO)
        val_images = images[:val_count]
        train_images = images[val_count:]

        for split, split_images in [("train", train_images), ("val", val_images)]:
            dst_img_dir = DST_DIR / split / "images"
            dst_lbl_dir = DST_DIR / split / "labels"

            for img_path in split_images:
                new_stem = f"neg_{prefix}_{img_path.stem}"
                shutil.copy2(img_path, dst_img_dir / f"{new_stem}{img_path.suffix}")
                (dst_lbl_dir / f"{new_stem}.txt").write_text("", encoding="utf-8")

        grand_total_train += len(train_images)
        grand_total_val += len(val_images)
        print(f"{src_dir.name}: added {len(train_images)} to train, {len(val_images)} to val")

    # Ensure data.yaml stays 1-class ('fire') so empty .txt files act as negatives
    yaml_content = (
        "path: .\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n\n"
        "nc: 1\n"
        "names: ['fire']\n"
    )
    (DST_DIR / "data.yaml").write_text(yaml_content, encoding="utf-8")

    print(f"\nDone! Total negatives merged -> train: {grand_total_train}, val: {grand_total_val}")


if __name__ == "__main__":
    merge_negatives()