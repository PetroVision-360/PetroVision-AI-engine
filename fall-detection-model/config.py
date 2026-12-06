"""Project settings and paths."""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yolov8m-pose.pt")
OUTPUT_VIDEO_PATH = os.path.join(BASE_DIR, "output_warning_video.mp4")
SCREENSHOT_DIR = os.path.join(BASE_DIR, "fall_screenshots")

# General settings
DEVICE = "cpu"
BUFFER_SIZE = 5  # Frames used for hip-drop speed per track.

# Time a fall must persist before saving a screenshot.
FALL_DURATION_THRESHOLD_SEC = 3.0

# Time before clearing an unseen track or fall zone.
OCCLUSION_TOLERANCE_SEC = 2.5

# Posture thresholds
TORSO_ANGLE_FALL_DEG = 60.0      # torso tilt >= this => lying/falling signal
TORSO_ANGLE_UPRIGHT_DEG = 30.0   # torso tilt < this => reads as clearly upright
HEIGHT_RATIO_FALL = 0.55         # current height / this track's standing height
SEVERE_HEIGHT_RATIO_FALL = 0.35  # Sharp height drop.
LEG_COLLAPSE_RATIO = 0.15        # Knee-ankle gap / standing height.
DROP_SPEED_FAST_PCT = 2.0        # Fast normalized hip-drop speed.
ASPECT_RATIO_WIDE = 1.15         # Wide bounding box threshold.

# Fall-zone matching
ZONE_MATCH_MAX_DIST_RATIO = 0.2

# Runtime settings
INPUT_SOURCE = 0  # Use a camera index or video path.
SHOW_LIVE_WINDOW = True
SAVE_OUTPUT_VIDEO = False
WINDOW_NAME = "Fall Detection - press q to quit"

# Network stream settings
STREAM_RECONNECT_ENABLED = True
STREAM_RECONNECT_DELAY_SEC = 3.0     # Delay between reconnect attempts.
STREAM_MAX_RECONNECT_ATTEMPTS = 0    # 0 = retry forever.
STREAM_INITIAL_CONNECT_ATTEMPTS = 5  # Initial connection retries.

