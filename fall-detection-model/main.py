"""
Entry point.
IMPORTANT:
- Run this file to open the laptop camera and show the magic 😉
     posture detection (Standing / Sitting / Falling).
- Edit INPUT_SOURCE in config.py to change the input source.
"""

import logging
import os

import config as cfg
from functions import process_source


def _resolve_input_source():
    """Read the input source from the environment or config."""
    env_value = os.environ.get("INPUT_SOURCE")
    if env_value is None:
        return cfg.INPUT_SOURCE
    return int(env_value) if env_value.isdigit() else env_value


def _resolve_bool_env(name: str, default: bool) -> bool:
    env_value = os.environ.get(name)
    if env_value is None:
        return default
    return env_value.strip().lower() in ("1", "true", "yes", "on")


def main() -> None:
    result = process_source(
        input_source=_resolve_input_source(),
        output_path=cfg.OUTPUT_VIDEO_PATH,
        show_live_window=_resolve_bool_env("SHOW_LIVE_WINDOW", cfg.SHOW_LIVE_WINDOW),
        save_output_video=_resolve_bool_env(
            "SAVE_OUTPUT_VIDEO", cfg.SAVE_OUTPUT_VIDEO
        ),
        window_name=cfg.WINDOW_NAME,
    )

    logging.info(
        "Done. Output video: %s | Falling frames: %d | Screenshots: %d",
        result["output_path"],
        result["fall_frames"],
        len(result["screenshots"]),
    )
    for shot in result["screenshots"]:
        logging.info(
            "  Zone %s -> %s (%.1fs into the video)",
            shot["zone_id"],
            shot["path"],
            shot["video_timestamp_sec"],
        )


if __name__ == "__main__":
    main()
