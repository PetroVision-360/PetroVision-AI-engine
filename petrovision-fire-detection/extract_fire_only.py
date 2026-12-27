import shutil
from pathlib import Path

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "fire_and_smoke"
DST_DIR = BASE_DIR / "fire_only"

# Map source folder names (Roboflow uses 'valid') to desired destination names
SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "test": "test",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIRE_CLASS_ID = "0"  # From names: ['fire', 'smoke']


def filter_fire_only():
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Source folder not found: {SRC_DIR}")

    total_kept = 0

    for src_split, dst_split in SPLIT_MAP.items():
        # Fallback in case your source folder already uses 'val' instead of 'valid'
        src_split_dir = SRC_DIR / src_split
        if not src_split_dir.exists() and src_split == "valid":
            src_split_dir = SRC_DIR / "val"

        src_img_dir = src_split_dir / "images"
        src_lbl_dir = src_split_dir / "labels"

        if not src_img_dir.exists():
            print(f"[Warning] Skipping missing folder: {src_img_dir}")
            continue

        dst_img_dir = DST_DIR / dst_split / "images"
        dst_lbl_dir = DST_DIR / dst_split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        kept_count = 0

        for img_path in src_img_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            # Keep only bounding boxes belonging to class '0' (fire) and drop class '1' (smoke)
            fire_lines = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts and parts[0] == FIRE_CLASS_ID:
                    fire_lines.append(" ".join(parts))

            # Only copy images that contain at least one fire annotation
            if fire_lines:
                shutil.copy2(img_path, dst_img_dir / img_path.name)
                (dst_lbl_dir / f"{img_path.stem}.txt").write_text(
                    "\n".join(fire_lines) + "\n", encoding="utf-8"
                )
                kept_count += 1
                total_kept += 1

        print(f"{dst_split}: copied {kept_count} fire-only images")

    # Write updated 1-class data.yaml
    yaml_content = (
        "train: ../train/images\n"
        "val: ../val/images\n"
        "test: ../test/images\n\n"
        "nc: 1\n"
        "names: ['fire']\n"
    )
    (DST_DIR / "data.yaml").write_text(yaml_content, encoding="utf-8")

    print(f"\nDone! Total fire-only images saved to '{DST_DIR}': {total_kept}")
    print(f"Created updated config: '{DST_DIR / 'data.yaml'}'")


if __name__ == "__main__":
    filter_fire_only()

# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "fire_only_2"
DST_DIR = BASE_DIR / "fire_only"

# Map fire_only_2 folder names to fire_only folder names
SPLIT_MAP = {
    "train": "train",
    "valid": "val",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIRE_CLASS_ID = "0"


def merge_fire_only_2():
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Source folder not found: {SRC_DIR}")
    if not DST_DIR.exists():
        raise FileNotFoundError(f"Destination folder not found: {DST_DIR}")

    total_merged = 0

    for src_split, dst_split in SPLIT_MAP.items():
        src_split_dir = SRC_DIR / src_split
        if not src_split_dir.exists() and src_split == "valid":
            src_split_dir = SRC_DIR / "val"

        src_img_dir = src_split_dir / "images"
        src_lbl_dir = src_split_dir / "labels"

        if not src_img_dir.exists():
            print(f"[Warning] Skipping missing folder: {src_img_dir}")
            continue

        dst_img_dir = DST_DIR / dst_split / "images"
        dst_lbl_dir = DST_DIR / dst_split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        merged_count = 0

        for img_path in src_img_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            # Keep all class '0' (fire) bounding boxes
            fire_lines = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if parts and parts[0] == FIRE_CLASS_ID:
                    fire_lines.append(" ".join(parts))

            if fire_lines:
                new_stem = f"ds2_{img_path.stem}"
                shutil.copy2(img_path, dst_img_dir / f"{new_stem}{img_path.suffix}")
                (dst_lbl_dir / f"{new_stem}.txt").write_text(
                    "\n".join(fire_lines) + "\n", encoding="utf-8"
                )
                merged_count += 1
                total_merged += 1

        print(f"{src_split} -> {dst_split}: merged {merged_count} fire images")

    print(f"\nDone! Total new fire images merged into '{DST_DIR}': {total_merged}")


if __name__ == "__main__":
    merge_fire_only_2()

