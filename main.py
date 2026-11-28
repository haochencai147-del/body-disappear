from __future__ import annotations

import argparse
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import cv2

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "body-disappear-matplotlib"),
)

from audio import TouchSounds
from tracking import AppConfig, HandGestureTracker, MotionAnalyzer, PoseTracker
from visuals import StageRenderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Held Bodies choreographic archive")
    parser.add_argument("--camera", type=int, default=0, help="camera device index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", default="models/pose_landmarker_full.task")
    parser.add_argument(
        "--gesture-model",
        default="models/gesture_recognizer.task",
    )
    parser.add_argument(
        "--tracking-grace",
        type=int,
        default=15,
        help="frames to bridge during a brief body-tracking dropout",
    )
    return parser.parse_args()


def open_camera(config: AppConfig) -> cv2.VideoCapture:
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(config.camera_index, backend)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.capture_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.capture_height)
    camera.set(cv2.CAP_PROP_FPS, config.target_fps)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open the camera. Check --camera index and camera permission."
        )
    return camera


def set_window_background(window_name: str) -> None:
    if platform.system() != "Darwin":
        return

    from AppKit import (
        NSApplication,
        NSBox,
        NSBoxCustom,
        NSColor,
        NSNoBorder,
        NSViewHeightSizable,
        NSViewWidthSizable,
        NSWindowBelow,
    )

    application = NSApplication.sharedApplication()
    # OpenCV's Cocoa backend can interpret UTF-8 window names as Mac Roman.
    cocoa_name = window_name.encode("utf-8").decode("mac_roman")
    window = next(
        (item for item in application.windows() if item.title() in (window_name, cocoa_name)),
        None,
    )
    if window is None:
        raise RuntimeError(f"Could not find window: {window_name}")
    view = window.contentView()
    background = NSBox.alloc().initWithFrame_(view.bounds())
    background.setBoxType_(NSBoxCustom)
    background.setBorderType_(NSNoBorder)
    background.setFillColor_(NSColor.blackColor())
    background.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
    view.addSubview_positioned_relativeTo_(background, NSWindowBelow, None)


def run(config: AppConfig) -> None:
    camera = open_camera(config)
    motion = MotionAnalyzer(smoothing=config.motion_smoothing)
    fullscreen = False
    started = time.monotonic()
    previous_frame_time = started
    fps = 0.0

    try:
        cv2.namedWindow(config.window_name, cv2.WINDOW_NORMAL)
        set_window_background(config.window_name)
        with TouchSounds() as sounds, PoseTracker(
            config.model_path,
            max_gap_frames=config.tracking_grace_frames,
        ) as tracker, HandGestureTracker(config.gesture_model_path) as hand_tracker:
            renderer = StageRenderer(on_node_touch=sounds.play)
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames.")

                frame = cv2.flip(frame, 1)
                now = time.monotonic()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = int((now - started) * 1000)
                tracking = tracker.process(rgb, timestamp_ms)
                gesture = hand_tracker.process(rgb, timestamp_ms)
                motion_state = motion.update(tracking.landmarks, now)

                dt = max(now - previous_frame_time, 1e-6)
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else fps * 0.9 + instant_fps * 0.1
                previous_frame_time = now

                output = renderer.render(
                    frame,
                    tracking.landmarks,
                    tracking.mask,
                    motion_state,
                    fps,
                    gesture=gesture.name,
                    hands=gesture.hands,
                )
                cv2.imshow(config.window_name, output)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("f"):
                    fullscreen = not fullscreen
                    mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(config.window_name, cv2.WND_PROP_FULLSCREEN, mode)
                elif key == ord("d"):
                    renderer.debug = not renderer.debug
                elif key == ord("m"):
                    renderer.mask_view = not renderer.mask_view
                elif key == ord("s"):
                    renderer.score_view = not renderer.score_view
                elif key == ord("i"):
                    renderer.interface = not renderer.interface
                elif key == ord("r"):
                    renderer.reset()
                    motion.reset()
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    config = AppConfig(
        camera_index=args.camera,
        capture_width=args.width,
        capture_height=args.height,
        model_path=args.model,
        gesture_model_path=args.gesture_model,
        tracking_grace_frames=max(0, args.tracking_grace),
    )
    try:
        run(config)
    except (FileNotFoundError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
