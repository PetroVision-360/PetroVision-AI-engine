from pathlib import Path
import shutil

# Anchors automatically to c:\Users\Yoma Hosam\Desktop\fire-detection
base_dir = Path(__file__).resolve().parent
dfire_root = base_dir / "DFireDataset"

# Handle double-nested folder if Windows created DFireDataset\DFireDataset
if (dfire_root / "DFireDataset" / "train").exists():
    dfire_root = dfire_root / "DFireDataset"

output_images = base_dir / "dfire_hard_negatives" / "images"
output_labels = base_dir / "dfire_hard_negatives" / "labels"
output_images.mkdir(parents=True, exist_ok=True)
output_labels.mkdir(parents=True, exist_ok=True)

image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
copied_count = 0

for split in ["train", "test"]:
    images_dir = dfire_root / split / "images"
    labels_dir = dfire_root / split / "labels"

    if not images_dir.exists():
        print(f"Warning: {images_dir} not found!")
        continue

    for img_path in images_dir.iterdir():
        if img_path.suffix.lower() not in image_exts:
            continue

        lbl_path = labels_dir / f"{img_path.stem}.txt"

        if not lbl_path.exists() or lbl_path.read_text(encoding="utf-8", errors="ignore").strip() == "":
            new_stem = f"dfire_neg_{split}_{img_path.stem}"
            shutil.copy2(img_path, output_images / f"{new_stem}{img_path.suffix.lower()}")
            (output_labels / f"{new_stem}.txt").write_text("", encoding="utf-8")
            copied_count += 1

print(f"Done! Extracted {copied_count} hard-negative image/label pairs into {output_images.parent}")


# Resolve paths relative to this script's location
BASE_DIR = Path(__file__).resolve().parent
KAGGLE_DIR = BASE_DIR / "kaggle"
OUTPUT_DIR = BASE_DIR / "kaggle_negatives"

SPLITS = ["train", "test", "val"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_negatives():
    out_images = OUTPUT_DIR / "images"
    out_labels = OUTPUT_DIR / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    total_copied = 0

    for split in SPLITS:
        img_dir = KAGGLE_DIR / split / "images"
        lbl_dir = KAGGLE_DIR / split / "labels"

        if not img_dir.exists():
            print(f"[Warning] Skipping missing folder: {img_dir}")
            continue

        split_count = 0
        for img_path in img_dir.iterdir():
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"

            # A YOLO negative has either no label file or an empty label file
            is_negative = False
            if not lbl_path.exists():
                is_negative = True
            elif lbl_path.read_text(encoding="utf-8").strip() == "":
                is_negative = True

            if is_negative:
                new_stem = f"{split}_{img_path.stem}"
                dest_img = out_images / f"{new_stem}{img_path.suffix}"
                dest_lbl = out_labels / f"{new_stem}.txt"

                shutil.copy2(img_path, dest_img)
                dest_lbl.write_text("", encoding="utf-8")

                split_count += 1
                total_copied += 1

        print(f"{split}: extracted {split_count} negative images")

    print(f"\nDone! Total negatives saved to '{OUTPUT_DIR}': {total_copied}")


if __name__ == "__main__":
    extract_negatives()
