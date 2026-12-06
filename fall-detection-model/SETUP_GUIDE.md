# Setup Guide

## Requirements

| Item | Requirement |
| --- | --- |
| Python | 3.10 or newer |
| Model | `yolov8m-pose.pt` |
| Input | Camera, video file, or network stream |

The first run downloads `yolov8m-pose.pt` automatically through Ultralytics. Later runs use the local file.

## 1. Create the Environment

Open PowerShell in the project folder:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\activate
```

Install the packages:

```powershell
pip install -r requirements.txt
```

## 2. Set the Input

Open `config.py` and set `INPUT_SOURCE`:

| Source | Value |
| --- | --- |
| Camera | `INPUT_SOURCE = 0` |
| Video | `INPUT_SOURCE = "fall.mp4"` |
| RTSP stream | `INPUT_SOURCE = "rtsp://user:password@host:port/stream"` |

To show the live window and save the processed video:

```python
SHOW_LIVE_WINDOW = True
SAVE_OUTPUT_VIDEO = True
```

## 3. Run

```powershell
python main.py
```

The program detects posture and writes the results to the configured output paths.

## Output

| Output | Location |
| --- | --- |
| Processed video | `output_warning_video.mp4` |
| Fall screenshots | `fall_screenshots/` |

## Optional Environment Settings

PowerShell can override the main settings without changing `config.py`:

```powershell
$env:INPUT_SOURCE = "fall.mp4"
$env:SHOW_LIVE_WINDOW = "false"
$env:SAVE_OUTPUT_VIDEO = "true"
python main.py
```

## Sample Videos

The sample videos are in `Media/`:

- `fall_test_output-1.mp4`: varied fall movements.
- `fall_test_output-2.mp4`: footage from the work environment.
