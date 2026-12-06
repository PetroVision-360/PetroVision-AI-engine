# Fall Detection Model

Real-time fall detection using human pose estimation and object tracking.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![YOLO](https://img.shields.io/badge/YOLOv8m-Pose-111111) ![License](https://img.shields.io/badge/License-Proprietary-red)

> **Closed Source.** Proprietary software. Copying, modification, distribution, or reuse requires written permission. See [License](#license).

## Features

- Classifies posture as `Standing`, `Sitting`, or `Falling`.
- Tracks people across video frames using BoT-SORT.
- Detects falls from posture, body proportions, and downward movement.
- Supports cameras, video files, and network streams (RTSP).
- Saves one screenshot for each person after a fall continues for 3 seconds.
- Saves the annotated output video.
## Tech Stack

| Area | Technology |
| --- | --- |
| Language | Python |
| Pose model | Ultralytics YOLOv8m Pose (`yolov8m-pose.pt`) |
| Tracking | BoT-SORT |
| Video processing | OpenCV |
| Numerical processing | NumPy |

## Detection Logic

The model uses body points and movement instead of a single rule:

- **Body angle:** the angle between the shoulders and hips shows how much the body is tilted.
- **Body height:** the current box height is compared with the person's standing height.
- **Leg position:** the distance between the knees and ankles helps detect a collapsed body.
- **Downward movement:** the hip center is tracked across recent frames to measure a fast drop.
- **Fall location:** each fall box is matched to the nearest active zone using its center and the frame diagonal. This keeps one fall as one event even if the tracking ID changes.
- **Screenshot rule:** one screenshot is saved for each fall zone after the person remains in the `Falling` state for 3 seconds.

These values are combined to classify the person as `Standing`, `Sitting`, or `Falling`.

## Project Structure

```text
fall-detection-model/
├── config.py
├── functions.py
├── main.py
├── requirements.txt
├── yolov8m-pose.pt
├── fall_screenshots/
└── Media/
    ├── fall_test_output-1.gif
    ├── fall_test_output-1.mp4
    ├── fall_test_output-2.gif
    └── fall_test_output-2.mp4
```

For installation and running instructions, see [SETUP_GUIDE.md](SETUP_GUIDE.md).

> The model file is excluded from Git because of its size. Ultralytics downloads `yolov8m-pose.pt` automatically on the first run when an internet connection is available.

## Media

### Multi-Direction Fall Test

Tests the model with forward, backward, side, and jumping falls.

![Multi-Direction Fall Test](Media/fall_test_output-1.gif)

### Workplace Test

Shows the model running in the target work environment.

![Workplace Test](Media/fall_test_output-2.gif)

## Output Directories

| Output | Location |
| --- | --- |
| Processed video | `output_warning_video.mp4` |
| Fall screenshots | `fall_screenshots/` |

## Troubleshooting & Known Limitations

- **Low light:** Poor lighting can reduce pose keypoint quality and detection accuracy.
- **Occlusion:** Objects blocking the body can interrupt tracking continuity.
- **Distance:** Distant subjects provide fewer reliable keypoints.
- **Similar movements:** Bending, squatting, or crouching can look like a fall; the 3-second delay helps reduce false positives.
- **Multiple people:** High crowd density may cause tracking ID switches; spatial fall zones help prevent duplicate events.

For detailed installation steps, see [SETUP_GUIDE](SETUP_GUIDE.md).

## License

![License](https://img.shields.io/badge/License-Proprietary--Closed--Source-red) ![Copyright](https://img.shields.io/badge/Copyright-2026-2b2b2b)

This project is **Proprietary & Closed Source**. All rights reserved.

See the full terms in [LICENSE](LICENSE).
