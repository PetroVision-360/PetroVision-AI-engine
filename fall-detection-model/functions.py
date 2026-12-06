"""Core functions for the fall-detection pipeline."""

import logging
import math
import os
import tempfile
import time
import uuid
from collections import deque
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO

import config as cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# Loads the pose model.
def load_model(model_path: str = cfg.MODEL_PATH) -> YOLO:
    try:
        if not os.path.exists(model_path):
            logging.info("Model not found. Downloading yolov8m-pose.pt...")
            model_path = "yolov8m-pose.pt"
        logging.info("Loading YOLO model from: %s", model_path)
        return YOLO(model_path)
    except Exception as error:
        logging.error("Failed to load YOLO model: %s", error)
        raise RuntimeError(f"YOLO Model Initialization Error: {error}") from error


# Creates the tracker configuration file.
def build_tracker_config(track_buffer_frames: int, with_reid: bool, path: str) -> str:
    content = (
        "tracker_type: botsort\n"
        "track_high_thresh: 0.25\n"
        "track_low_thresh: 0.1\n"
        "new_track_thresh: 0.25\n"
        f"track_buffer: {track_buffer_frames}\n"
        "match_thresh: 0.8\n"
        "fuse_score: True\n"
        "gmc_method: sparseOptFlow\n"
        "proximity_thresh: 0.5\n"
        "appearance_thresh: 0.15\n"
        f"with_reid: {with_reid}\n"
        "model: auto\n"
    )
    with open(path, "w") as config_file:
        config_file.write(content)
    return path


# Calculates a point's angle from the vertical axis.
def angle_from_vertical(top_point: np.ndarray, bottom_point: np.ndarray) -> float:
    dx = abs(float(bottom_point[0]) - float(top_point[0]))
    dy = abs(float(bottom_point[1]) - float(top_point[1]))
    if dx == 0.0 and dy == 0.0:
        return 0.0
    return math.degrees(math.atan2(dx, dy))


# Classifies a detected person by posture.
def classify_posture(
    keypoints: np.ndarray,
    box: np.ndarray,
    frame_height: int,
    drop_speed: float = 0.0,
    baseline_height: Optional[float] = None,
) -> Dict[str, Any]:
    left_shoulder, right_shoulder = keypoints[5], keypoints[6]
    left_hip, right_hip = keypoints[11], keypoints[12]
    shoulder_center = (left_shoulder + right_shoulder) / 2.0
    hip_center = (left_hip + right_hip) / 2.0
    torso_angle = angle_from_vertical(shoulder_center, hip_center)

    x1, y1, x2, y2 = map(int, box)
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    aspect_ratio = box_width / box_height
    normalized_drop_speed = (drop_speed / frame_height) * 100

    reference_height = baseline_height or (frame_height * 0.5)
    height_ratio = box_height / reference_height

    leg_gap_ratio = None
    if len(keypoints) > 16 and np.all(keypoints[[13, 14, 15, 16], 0] > 0):
        knee_y = (keypoints[13][1] + keypoints[14][1]) / 2.0
        ankle_y = (keypoints[15][1] + keypoints[16][1]) / 2.0
        leg_gap_ratio = (ankle_y - knee_y) / reference_height

    is_horizontal = torso_angle >= cfg.TORSO_ANGLE_FALL_DEG
    is_compressed = height_ratio < cfg.HEIGHT_RATIO_FALL
    is_severely_compressed = height_ratio < cfg.SEVERE_HEIGHT_RATIO_FALL
    legs_collapsed = leg_gap_ratio is not None and leg_gap_ratio < cfg.LEG_COLLAPSE_RATIO
    sudden_drop = normalized_drop_speed > cfg.DROP_SPEED_FAST_PCT
    wide_box = aspect_ratio > cfg.ASPECT_RATIO_WIDE

    camera_facing_fall = sudden_drop and is_severely_compressed

    if (
        (is_horizontal and (is_compressed or legs_collapsed))
        or (sudden_drop and (is_horizontal or wide_box))
        or camera_facing_fall
    ):
        posture = "Falling"
    elif is_compressed or torso_angle >= cfg.TORSO_ANGLE_UPRIGHT_DEG or wide_box:
        posture = "Sitting"
    else:
        posture = "Standing"

    return {
        "posture": posture,
        "torso_angle": round(torso_angle, 1),
        "height_ratio": round(height_ratio, 2),
        "leg_gap_ratio": round(leg_gap_ratio, 2) if leg_gap_ratio is not None else None,
        "aspect_ratio": round(aspect_ratio, 2),
        "box": [x1, y1, x2, y2],
    }


# Finds the closest active fall zone.
def match_zone(
    box: List[int],
    zones: List[Dict[str, Any]],
    frame_diagonal: float,
    exclude_ids: set,
) -> Optional[Dict[str, Any]]:
    box_center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    best, best_dist = None, None
    for zone in zones:
        if id(zone) in exclude_ids:
            continue
        last_box = zone["box"]
        last_center = ((last_box[0] + last_box[2]) / 2.0, (last_box[1] + last_box[3]) / 2.0)
        dist = math.hypot(box_center[0] - last_center[0], box_center[1] - last_center[1])
        if dist / frame_diagonal <= cfg.ZONE_MATCH_MAX_DIST_RATIO and (best_dist is None or dist < best_dist):
            best, best_dist = zone, dist
    return best


# Saves a screenshot for a sustained fall.
def save_fall_screenshot(
    frame: np.ndarray,
    zone_id: int,
    frame_index: int,
    timestamp_sec: float,
    output_dir: str,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    filename = f"fall_zone{zone_id}_frame{frame_index}_{timestamp_sec:.1f}s.jpg"
    path = os.path.join(output_dir, filename)
    if not cv2.imwrite(path, frame):
        raise IOError(f"Unable to save fall screenshot: {path}")
    logging.info("Saved fall screenshot for zone %s at %.1fs: %s", zone_id, timestamp_sec, path)
    return path


# Displays a frame and checks for the quit key.
def show_and_check_quit(frame: np.ndarray, window_name: str) -> bool:
    cv2.imshow(window_name, frame)
    return (cv2.waitKey(1) & 0xFF) != ord("q")


# Opens a video source with retry support.
def open_capture_with_retries(
    input_source: Union[str, int],
    max_attempts: int,
    delay_sec: float,
    context: str = "connect",
) -> Optional[cv2.VideoCapture]:
    attempt = 0
    while True:
        attempt += 1
        cap = cv2.VideoCapture(input_source)
        if cap.isOpened():
            if attempt > 1:
                logging.info("Reconnected to source on attempt %d (%s).", attempt, context)
            return cap
        cap.release()
        if 0 < max_attempts <= attempt:
            logging.error(
                "Giving up on %s after %d failed attempt(s).", context, attempt
            )
            return None
        logging.warning(
            "Failed to open source (%s), attempt %d%s. Retrying in %.1fs...",
            context,
            attempt,
            "" if max_attempts <= 0 else f"/{max_attempts}",
            delay_sec,
        )
        time.sleep(delay_sec)


# Processes the source and records sustained falls.
def process_source(
    input_source: Union[str, int],
    output_path: str = cfg.OUTPUT_VIDEO_PATH,
    model: Optional[YOLO] = None,
    screenshot_dir: str = cfg.SCREENSHOT_DIR,
    fall_duration_threshold_sec: float = cfg.FALL_DURATION_THRESHOLD_SEC,
    show_live_window: bool = False,
    save_output_video: bool = True,
    window_name: str = cfg.WINDOW_NAME,
) -> Dict[str, Any]:
    # Detect the source type and validate local files.
    is_stream_url = isinstance(input_source, str) and input_source.startswith(
        ("rtsp://", "http://", "https://")
    )
    is_local_file = isinstance(input_source, str) and not is_stream_url
    if is_local_file and not os.path.exists(input_source):
        raise FileNotFoundError(f"Input video file not found: {input_source}")

    # Open the source, with retries for network streams.
    cap = cv2.VideoCapture(input_source)
    if not cap.isOpened():
        cap.release()
        if is_stream_url:
            cap = open_capture_with_retries(
                input_source,
                max_attempts=cfg.STREAM_INITIAL_CONNECT_ATTEMPTS,
                delay_sec=cfg.STREAM_RECONNECT_DELAY_SEC,
                context="initial connect",
            )
            if cap is None:
                raise ValueError(f"Failed to open video source after retries: {input_source}")
        else:
            raise ValueError(f"Failed to open video source: {input_source}")

    # Read video properties and prepare the output writer.
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    if width == 0 or height == 0:
        cap.release()
        raise ValueError("Invalid video dimensions")

    writer = None
    if save_output_video:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            writer = None
            logging.warning("Unable to create output video file; continuing without saving.")

    # Load the detector and create tracker configuration files.
    detector = model or load_model()

    occlusion_buffer_frames = max(30, int(round(cfg.OCCLUSION_TOLERANCE_SEC * fps)))
    primary_tracker_path = os.path.join(
        tempfile.gettempdir(), f"fall_tracker_reid_{uuid.uuid4().hex}.yaml"
    )
    build_tracker_config(occlusion_buffer_frames, with_reid=True, path=primary_tracker_path)
    fallback_tracker_path: Optional[str] = None
    active_tracker_path = primary_tracker_path
    reid_active = True

    histories: Dict[int, deque] = {}
    baseline_heights: Dict[int, float] = {}
    missing_since: Dict[int, int] = {}
    grace_frames = max(1, int(round(cfg.OCCLUSION_TOLERANCE_SEC * fps)))

    fall_zones: List[Dict[str, Any]] = []
    frame_diagonal = math.hypot(width, height)

    fall_count = 0
    frame_index = 0
    reconnect_attempts = 0
    screenshots: List[Dict[str, Any]] = []

    # Process frames until the source ends or the user quits.
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                # Reconnect when a network stream drops.
                if not (is_stream_url and cfg.STREAM_RECONNECT_ENABLED):
                    break

                reconnect_attempts += 1
                if 0 < cfg.STREAM_MAX_RECONNECT_ATTEMPTS <= reconnect_attempts:
                    logging.error(
                        "Stream lost and max reconnect attempts (%d) exceeded. Stopping.",
                        cfg.STREAM_MAX_RECONNECT_ATTEMPTS,
                    )
                    break

                logging.warning("Stream read failed -- attempting to reconnect...")
                cap.release()
                new_cap = open_capture_with_retries(
                    input_source,
                    max_attempts=cfg.STREAM_MAX_RECONNECT_ATTEMPTS,
                    delay_sec=cfg.STREAM_RECONNECT_DELAY_SEC,
                    context="stream reconnect",
                )
                if new_cap is None:
                    break
                cap = new_cap
                histories.clear()
                baseline_heights.clear()
                missing_since.clear()
                fall_zones.clear()
                continue

            reconnect_attempts = 0
            frame_index += 1
            any_person_falling = False
            current_ids = set()
            zones_updated_this_frame = set()

            # Run tracking, then retry once without ReID if needed.
            try:
                results = detector.track(frame, persist=True, device=cfg.DEVICE, tracker=active_tracker_path, verbose=False)
            except Exception as error:
                logging.warning("Tracking failed on frame %d with '%s': %s", frame_index, active_tracker_path, error)
                if reid_active:
                    logging.warning(
                        "Disabling ReID and retrying with plain BoT-SORT tracking."
                    )
                    fallback_tracker_path = os.path.join(
                        tempfile.gettempdir(), f"fall_tracker_plain_{uuid.uuid4().hex}.yaml"
                    )
                    build_tracker_config(occlusion_buffer_frames, with_reid=False, path=fallback_tracker_path)
                    active_tracker_path = fallback_tracker_path
                    reid_active = False
                    try:
                        results = detector.track(
                            frame,
                            persist=True,
                            device=cfg.DEVICE,
                            tracker=active_tracker_path,
                            verbose=False,
                        )
                    except Exception as error2:
                        logging.warning("Tracking still failing on frame %d: %s", frame_index, error2)
                        if writer is not None:
                            writer.write(frame)
                        if show_live_window and not show_and_check_quit(frame, window_name):
                            break
                        continue
                else:
                    if writer is not None:
                        writer.write(frame)
                    if show_live_window and not show_and_check_quit(frame, window_name):
                        break
                    continue

            # Classify detections and update fall zones.
            for result in results:
                if result.keypoints is not None and result.keypoints.data.shape[-1] >= 3:
                    result.keypoints.data = result.keypoints.data.clone()
                    result.keypoints.data[:, :5, 2] = 0
                frame = result.plot(img=frame, boxes=False, labels=False)
                if result.keypoints is None or result.boxes is None or result.boxes.id is None:
                    continue
                keypoints_data = result.keypoints.xy.cpu().numpy()
                boxes_data = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.int().cpu().tolist()
                current_ids.update(track_ids)

                for index, track_id in enumerate(track_ids):
                    keypoints = keypoints_data[index]
                    if len(keypoints) < 13 or not np.all(keypoints[[5, 6, 11, 12], 0] > 0):
                        continue
                    missing_since.pop(track_id, None)
                    history = histories.setdefault(track_id, deque(maxlen=cfg.BUFFER_SIZE))
                    hip_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
                    history.append(hip_y)
                    drop_speed = history[-1] - history[0] if len(history) >= 2 else 0.0

                    posture = classify_posture(
                        keypoints, boxes_data[index], height, drop_speed, baseline_heights.get(track_id)
                    )

                    if posture["posture"] == "Standing":
                        box_height = posture["box"][3] - posture["box"][1]
                        baseline_heights[track_id] = max(baseline_heights.get(track_id, 0), box_height)

                    if posture["posture"] == "Falling":
                        any_person_falling = True
                        zone = match_zone(posture["box"], fall_zones, frame_diagonal, zones_updated_this_frame)
                        if zone is None:
                            zone = {
                                "box": posture["box"],
                                "start_frame": frame_index,
                                "last_seen_frame": frame_index,
                                "screenshot_taken": False,
                            }
                            fall_zones.append(zone)
                        else:
                            zone["box"] = posture["box"]
                            zone["last_seen_frame"] = frame_index
                        zones_updated_this_frame.add(id(zone))

                        duration = (frame_index - zone["start_frame"]) / fps
                        if duration >= fall_duration_threshold_sec and not zone["screenshot_taken"]:
                            zone["screenshot_taken"] = True
                            zone["duration_at_screenshot"] = duration

                    x1, y1, x2, y2 = posture["box"]
                    colors = {
                        "Falling": (0, 0, 255),
                        "Sitting": (0, 165, 255),
                        "Standing": (0, 255, 0),
                    }
                    color = colors[posture["posture"]]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    # Deliberately no track_id in the on-screen label.
                    cv2.putText(
                        frame,
                        f"{posture['posture']} ({posture['torso_angle']} deg)",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            # Remove tracks that have been missing too long.
            for track_id in list(histories):
                if track_id in current_ids:
                    continue
                missing_since.setdefault(track_id, frame_index)
                if frame_index - missing_since[track_id] >= grace_frames:
                    histories.pop(track_id, None)
                    baseline_heights.pop(track_id, None)
                    missing_since.pop(track_id, None)

            # Remove inactive fall zones.
            fall_zones[:] = [
                z for z in fall_zones
                if frame_index - z["last_seen_frame"] < grace_frames
            ]

            # Save screenshots that reached the fall threshold.
            for zone_index, zone in enumerate(fall_zones):
                if zone["screenshot_taken"] and "path" not in zone:
                    video_timestamp_sec = frame_index / fps
                    path = save_fall_screenshot(
                        frame, zone_index, frame_index, video_timestamp_sec, screenshot_dir
                    )
                    zone["path"] = path
                    screenshots.append(
                        {
                            "zone_id": zone_index,
                            "frame_index": frame_index,
                            "video_timestamp_sec": round(video_timestamp_sec, 2),
                            "fall_duration_sec": round(zone["duration_at_screenshot"], 2),
                            "path": path,
                        }
                    )

            if any_person_falling:
                fall_count += 1

            # Write the frame and update the preview window.
            if writer is not None:
                writer.write(frame)

            if show_live_window:
                if not show_and_check_quit(frame, window_name):
                    break
    finally:
        # Release resources and remove temporary tracker files.
        cap.release()
        if writer is not None:
            writer.release()
        if show_live_window:
            cv2.destroyAllWindows()
        for tracker_path in {primary_tracker_path, fallback_tracker_path}:
            if tracker_path and os.path.exists(tracker_path):
                try:
                    os.remove(tracker_path)
                except OSError:
                    pass

    return {
        "success": True,
        "output_path": output_path if writer is not None else None,
        "fall_frames": fall_count,
        "screenshots": screenshots,
    }
