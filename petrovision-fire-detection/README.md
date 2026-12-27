# Fire Detection Model

Real-time fire detection using deep learning object detection with hard-negative filtering to eliminate false alarms on warm-toned objects.

![Python](https://shields.io) ![YOLO](https://shields.io) ![License](https://shields.io)

> **Closed Source.** Proprietary software. Copying, modification, distribution, or reuse requires written permission. See [License](#license).

## Features

- Detects active `fire` instances as a dedicated single-class (`nc: 1`) object detector.
- Trained with over **12,200 hard-negative samples** (yellow, orange, and red distractors) to suppress false positives.
- Includes end-to-end dataset preprocessing scripts for class filtering, negative extraction, merging, and integrity verification.
- Includes Kaggle training and interactive evaluation notebooks (`fire_obj_det.ipynb` and `fire_det_test.ipynb`).
- Supports live webcams, video files, and static image inference with clear `FIRE DETECTED` / `NO FIRE` overlays.

## Tech Stack

| Area | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Detection Model | Ultralytics YOLO26s (`yolo26s.pt` -> `best.pt`) |
| Training Environment | Kaggle Cloud GPU (`GPU T4 x2`) |
| Video & Image Processing | OpenCV (`cv2`) |
| Interactive Testing | Gradio & IPython |
| Numerical Processing | NumPy & Pandas |

## Dataset Preparation & Training Pipeline

To prevent false positives on non-fire light sources and warm colors, the training pipeline combined multiple fire datasets with curated hard negatives:

- **Class Consolidation (`extract_fire_only.py`):** Filtered multi-class fire-and-smoke datasets to retain strictly `fire` annotations (`class 0`) and unified external datasets into a single-class schema (`names: ['fire']`).
- **Hard-Negative Extraction (`extract_negatives.py`):** Extracted empty-label (`0-byte` `.txt`) background samples from **D-Fire** and **Kaggle Red/Flame-Like Negatives** so the model explicitly penalizes false detections on orange lights, reflections, and warm objects.
- **Leakage-Safe Merging (`merge_pos_and_neg.py`):** Preserved original `train`, `val`, and `test` partitions across merged sources to prevent augmented copies from leaking across splits.
- **Dataset Verification (`verify_dataset.py`):** Validated image-to-label pairing, confirmed zero missing or orphan files, and verified class ID integrity across all splits.
- **Training & Evaluation (`notebooks/`):** Trained the model on Kaggle (`fire_obj_det.ipynb`) using **25,322 training images** (14,920 positive fire / 10,402 hard negatives) and validated on **3,213 validation images** (1,378 positive fire / 1,835 hard negatives) at `640x640` resolution, followed by inference testing (`fire_det_test.ipynb`).

## Project Structure

```text
fire-detection/
├── Media/
│   ├── test_1.jpg
│   ├── test_2.jpg
│   ├── test_3.jpg
│   └── true_neg_test.jpg
├── notebooks/
│   ├── fire_obj_det.ipynb
│   └── fire_det_test.ipynb
├── results/
│   ├── weights/
│   │   └── best.pt
│   ├── args.yaml
│   ├── labels.jpg
│   └── results.csv
├── extract_fire_only.py
├── extract_negatives.py
├── merge_pos_and_neg.py
├── verify_dataset.py
└── README.md
