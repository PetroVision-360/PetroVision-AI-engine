from pathlib import Path
import random
import cv2

dataset_dir = Path(__file__).resolve().parent / "fire_only"
preview_dir = Path(__file__).resolve().parent / "verification_previews"
preview_dir.mkdir(exist_ok=True)

image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "val", "test"]:
    img_dir = dataset_dir / split / "images"
    lbl_dir = dataset_dir / split / "labels"

    if not img_dir.exists():
        print(f"[{split}] Folder not found, skipping.")
        continue

    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in image_exts}
    labels = {p.stem: p for p in lbl_dir.glob("*.txt")}

    missing_labels = set(images.keys()) - set(labels.keys())
    orphan_labels = set(labels.keys()) - set(images.keys())

    pos_stems, neg_stems, bad_lines = [], [], []

    for stem, lbl_path in labels.items():
        text = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
        if text == "":
            neg_stems.append(stem)
            continue

        pos_stems.append(stem)
        for line_num, line in enumerate(text.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                bad_lines.append((lbl_path.name, line_num, f"Expected 5 values, got {len(parts)}"))
                continue
            cls_id = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
            if cls_id != 0:
                bad_lines.append((lbl_path.name, line_num, f"Class ID is {cls_id}, expected 0"))
            if not all(0.0 <= c <= 1.0 for c in coords):
                bad_lines.append((lbl_path.name, line_num, f"Out-of-bounds coords: {coords}"))

    print(f"=== {split.upper()} SUMMARY ===")
    print(f"Total images: {len(images)} | Total labels: {len(labels)}")
    print(f"Positive (fire): {len(pos_stems)} | Hard-negative (empty): {len(neg_stems)}")
    print(f"Images missing .txt: {len(missing_labels)} | Orphan .txt files: {len(orphan_labels)}")
    print(f"Malformed / non-zero class lines: {len(bad_lines)}")
    if bad_lines[:5]:
        print("Sample issues:", bad_lines[:5])
    print()

    # Save 10 random positive + 10 random negative annotated previews
    sample_stems = random.sample(pos_stems, min(10, len(pos_stems))) + random.sample(neg_stems, min(10, len(neg_stems)))
    for stem in sample_stems:
        if stem not in images:
            continue
        img = cv2.imread(str(images[stem]))
        if img is None:
            continue
        h, w = img.shape[:2]
        text = labels[stem].read_text(encoding="utf-8", errors="ignore").strip()

        if text == "":
            cv2.putText(img, "NEGATIVE (0 boxes)", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        else:
            for line in text.splitlines():
                cls_id, xc, yc, bw, bh = map(float, line.split())
                x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
                x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img, f"fire ({int(cls_id)})", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imwrite(str(preview_dir / f"{split}_{stem}.jpg"), img)

print(f"Spot-check images saved to: {preview_dir}")
