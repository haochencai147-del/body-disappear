from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Sequence

import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class AppConfig:
    camera_index: int = 0
    capture_width: int = 1280
    capture_height: int = 720
    target_fps: int = 30
    model_path: str = "models/pose_landmarker_full.task"
    gesture_model_path: str = "models/gesture_recognizer.task"
    motion_smoothing: float = 0.18
    tracking_grace_frames: int = 15
    window_name: str = "Held Bodies — Choreographic Archive"


# Shoulders, elbows, wrists, hips, knees and ankles carry most choreographic motion.
MOTION_LANDMARKS = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])


@dataclass(frozen=True)
class MotionState:
    energy: float = 0.0
    raw_energy: float = 0.0
    acceleration: float = 0.0
    is_still: bool = True
    action: str = "STILL"
    action_confidence: float = 0.0
    travel_speed: float = 0.0
    local_energy: float = 0.0
    center_x: float = 0.5


class MotionAnalyzer:
    """Converts landmark displacement into a stable, frame-rate-independent signal."""

    def __init__(self, smoothing: float = 0.18, still_threshold: float = 0.07):
        self.smoothing = float(np.clip(smoothing, 0.01, 1.0))
        self.still_threshold = still_threshold
        self._previous_points: Optional[np.ndarray] = None
        self._previous_time: Optional[float] = None
        self._energy = 0.0
        self._travel_speed = 0.0
        self._local_energy = 0.0
        self._action_history: Deque[str] = deque(maxlen=7)

    def reset(self) -> None:
        self._previous_points = None
        self._previous_time = None
        self._energy = 0.0
        self._travel_speed = 0.0
        self._local_energy = 0.0
        self._action_history.clear()

    def _stable_action(self, candidate: str) -> tuple[str, float]:
        self._action_history.append(candidate)
        counts = Counter(self._action_history)
        action, count = counts.most_common(1)[0]
        return action, count / len(self._action_history)

    def update(self, landmarks: Optional[Sequence], now: float) -> MotionState:
        if not landmarks:
            self._previous_points = None
            self._previous_time = None
            self._energy *= 0.9
            self._action_history.clear()
            return MotionState(energy=self._energy, is_still=True, action="SEARCHING")

        points = np.array(
            [
                [
                    landmark.x,
                    landmark.y,
                    getattr(landmark, "z", 0.0),
                    landmark.visibility,
                ]
                for landmark in landmarks
            ],
            dtype=np.float32,
        )

        if self._previous_points is None or self._previous_time is None:
            self._previous_points = points
            self._previous_time = now
            return MotionState(center_x=float(np.mean(points[[23, 24], 0])))

        dt = max(now - self._previous_time, 1.0 / 120.0)
        selected = MOTION_LANDMARKS
        visible = (
            (points[selected, 3] > 0.55)
            & (self._previous_points[selected, 3] > 0.55)
        )
        if np.count_nonzero(visible) < 4:
            self._previous_points = points
            self._previous_time = now
            self._energy *= 0.9
            return MotionState(energy=self._energy, is_still=True, action="SEARCHING")

        displacement = np.linalg.norm(
            points[selected][visible, :2]
            - self._previous_points[selected][visible, :2],
            axis=1,
        )
        raw_energy = float(np.median(displacement) / dt)
        raw_energy = float(np.clip(raw_energy, 0.0, 3.0))

        old_energy = self._energy
        self._energy += self.smoothing * (raw_energy - self._energy)
        acceleration = (self._energy - old_energy) / dt

        hip_visible = all(points[index, 3] > 0.5 for index in (23, 24))
        previous_hip_visible = all(
            self._previous_points[index, 3] > 0.5 for index in (23, 24)
        )
        center = np.mean(points[[23, 24], :2], axis=0)
        previous_center = np.mean(self._previous_points[[23, 24], :2], axis=0)
        if not (hip_visible and previous_hip_visible):
            center = np.mean(points[[11, 12], :2], axis=0)
            previous_center = np.mean(self._previous_points[[11, 12], :2], axis=0)

        raw_travel = float(np.linalg.norm(center - previous_center) / dt)
        self._travel_speed += 0.2 * (raw_travel - self._travel_speed)

        local_current = points[selected][visible, :2] - center
        local_previous = self._previous_points[selected][visible, :2] - previous_center
        # Mean displacement preserves intentional one-limb gestures that the
        # robust whole-body median (correctly) treats as outliers.
        raw_local = float(
            np.mean(np.linalg.norm(local_current - local_previous, axis=1)) / dt
        )
        self._local_energy += 0.2 * (raw_local - self._local_energy)

        torso = max(
            float(
                np.linalg.norm(
                    np.mean(points[[11, 12], :2], axis=0)
                    - np.mean(points[[23, 24], :2], axis=0)
                )
            ),
            0.04,
        )
        shoulder_width = float(np.linalg.norm(points[11, :2] - points[12, :2]))
        wrist_span = float(np.linalg.norm(points[15, :2] - points[16, :2]))
        profile_ratio = shoulder_width / torso

        if self._travel_speed > 0.13:
            candidate = "TRAVELLING"
        elif profile_ratio < 0.38 and self._local_energy > 0.055:
            candidate = "TURNING"
        elif wrist_span / torso > 2.1 and self._local_energy > 0.02:
            candidate = "EXPANDING"
        elif self._energy < self.still_threshold and self._local_energy < 0.025:
            candidate = "STILL"
        elif self._local_energy > 0.32:
            candidate = "GESTURING"
        else:
            candidate = "MOVING"
        action, confidence = self._stable_action(candidate)

        self._previous_points = points
        self._previous_time = now
        return MotionState(
            energy=self._energy,
            raw_energy=raw_energy,
            acceleration=acceleration,
            is_still=self._energy < self.still_threshold,
            action=action,
            action_confidence=confidence,
            travel_speed=self._travel_speed,
            local_energy=self._local_energy,
            center_x=float(center[0]),
        )


@dataclass(frozen=True)
class TrackingResult:
    landmarks: Optional[Sequence]
    mask: Optional[np.ndarray]
    predicted: bool = False
    missing_frames: int = 0

    @property
    def detected(self) -> bool:
        return self.landmarks is not None


@dataclass(frozen=True)
class TrackedHand:
    wrist_index: int
    landmarks: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class GestureResult:
    name: str = "NO_HAND"
    confidence: float = 0.0
    hand_count: int = 0
    hands: tuple[TrackedHand, ...] = ()


@dataclass(frozen=True)
class TrackedLandmark:
    """Small, renderer-friendly copy of a MediaPipe landmark."""

    x: float
    y: float
    z: float
    visibility: float


class OneEuroVectorFilter:
    """Adaptive low-pass filter: stable at rest and responsive in motion."""

    def __init__(
        self,
        min_cutoff: float = 1.15,
        beta: float = 6.0,
        derivative_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self._raw: Optional[np.ndarray] = None
        self._filtered: Optional[np.ndarray] = None
        self._derivative: Optional[np.ndarray] = None
        self._timestamp: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray:
        tau = 1.0 / (2.0 * np.pi * np.asarray(cutoff, dtype=np.float32))
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._raw = None
        self._filtered = None
        self._derivative = None
        self._timestamp = None

    def update(self, values: np.ndarray, timestamp: float) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if self._raw is None or self._filtered is None or self._timestamp is None:
            self._raw = values.copy()
            self._filtered = values.copy()
            self._derivative = np.zeros_like(values)
            self._timestamp = timestamp
            return values.copy()

        dt = float(np.clip(timestamp - self._timestamp, 1.0 / 120.0, 0.25))
        derivative = (values - self._raw) / dt
        derivative_alpha = self._alpha(self.derivative_cutoff, dt)
        filtered_derivative = (
            derivative_alpha * derivative
            + (1.0 - derivative_alpha) * self._derivative
        )
        cutoff = self.min_cutoff + self.beta * np.abs(filtered_derivative)
        value_alpha = self._alpha(cutoff, dt)
        filtered = value_alpha * values + (1.0 - value_alpha) * self._filtered

        self._raw = values.copy()
        self._filtered = filtered.copy()
        self._derivative = filtered_derivative.copy()
        self._timestamp = timestamp
        return filtered


class PoseContinuityFilter:
    """Smooth pose jitter and bridge brief detector dropouts."""

    def __init__(
        self,
        max_gap_frames: int = 15,
        min_cutoff: float = 1.15,
        beta: float = 6.0,
    ):
        self.max_gap_frames = max(0, int(max_gap_frames))
        self._points: Optional[np.ndarray] = None
        self._mask: Optional[np.ndarray] = None
        self._missing_frames = 0
        self._clock = 0.0
        self._filter = OneEuroVectorFilter(min_cutoff=min_cutoff, beta=beta)

    @staticmethod
    def _as_array(landmarks: Sequence) -> np.ndarray:
        return np.asarray(
            [
                [
                    point.x,
                    point.y,
                    getattr(point, "z", 0.0),
                    getattr(point, "visibility", 1.0),
                ]
                for point in landmarks
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _as_landmarks(points: np.ndarray) -> tuple[TrackedLandmark, ...]:
        return tuple(TrackedLandmark(*map(float, point)) for point in points)

    def reset(self) -> None:
        self._points = None
        self._mask = None
        self._missing_frames = 0
        self._filter.reset()

    def update(
        self,
        landmarks: Optional[Sequence],
        mask: Optional[np.ndarray],
        timestamp_ms: Optional[int] = None,
    ) -> TrackingResult:
        if timestamp_ms is None:
            self._clock += 1.0 / 30.0
        else:
            self._clock = timestamp_ms / 1000.0
        if landmarks:
            current = self._as_array(landmarks)
            current[:, :3] = self._filter.update(current[:, :3], self._clock)

            self._points = current.copy()
            self._mask = None if mask is None else mask.copy()
            self._missing_frames = 0
            return TrackingResult(
                landmarks=self._as_landmarks(current),
                mask=mask,
            )

        if self._points is None or self._missing_frames >= self.max_gap_frames:
            self.reset()
            return TrackingResult(landmarks=None, mask=None)

        self._missing_frames += 1
        progress = self._missing_frames / max(self.max_gap_frames, 1)
        held = self._points.copy()
        held[:, 3] *= 1.0 - progress * 0.22
        faded_mask = None
        if self._mask is not None:
            faded_mask = self._mask * max(0.0, 1.0 - progress)
        return TrackingResult(
            landmarks=self._as_landmarks(held),
            mask=faded_mask,
            predicted=True,
            missing_frames=self._missing_frames,
        )


class PoseTracker:
    """MediaPipe pose tracker with a full-body segmentation mask."""

    def __init__(self, model_path: str, max_gap_frames: int = 15):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Pose model not found: {path}. See README.md for setup instructions."
            )

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(path),
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.55,
            min_pose_presence_confidence=0.55,
            min_tracking_confidence=0.55,
            output_segmentation_masks=True,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        self._continuity = PoseContinuityFilter(max_gap_frames=max_gap_frames)

    def process(self, rgb_frame: np.ndarray, timestamp_ms: int) -> TrackingResult:
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
        mask = None
        if result.segmentation_masks:
            mask = np.asarray(result.segmentation_masks[0].numpy_view(), dtype=np.float32).copy()
        return self._continuity.update(landmarks, mask, timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class HandGestureTracker:
    """Recognize an open palm or closed fist from up to two hands."""

    def __init__(self, model_path: str, inference_stride: int = 2):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Gesture model not found: {path}")
        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(path),
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(
            options
        )
        self._last_timestamp_ms = -1
        self._frame = 0
        self._stride = max(1, int(inference_stride))
        self._last_result = GestureResult()

    @staticmethod
    def choose_gesture(gestures: Sequence, threshold: float = 0.55) -> GestureResult:
        candidates: list[tuple[str, float]] = []
        for hand in gestures:
            if not hand:
                continue
            category = hand[0]
            name = getattr(category, "category_name", "None") or "None"
            score = float(getattr(category, "score", 0.0))
            if score >= threshold:
                candidates.append((name, score))
        if not candidates:
            return GestureResult(hand_count=len(gestures))

        # A fist on either hand is an intentional capture command and takes
        # priority if the other hand is open at the same time.
        for wanted, output in (
            ("Closed_Fist", "CLOSED_FIST"),
            ("Open_Palm", "OPEN_PALM"),
        ):
            matching = [score for name, score in candidates if name == wanted]
            if matching:
                return GestureResult(output, max(matching), len(gestures))
        return GestureResult("OTHER", max(score for _name, score in candidates), len(gestures))

    def process(self, rgb_frame: np.ndarray, timestamp_ms: int) -> GestureResult:
        self._frame += 1
        if self._frame % self._stride != 1 % self._stride:
            return self._last_result
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._recognizer.recognize_for_video(image, timestamp_ms)
        gesture = self.choose_gesture(result.gestures)
        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            if not handedness or len(landmarks) != 21:
                continue
            side = handedness[0].category_name
            if side not in ("Left", "Right"):
                continue
            hands.append(
                TrackedHand(
                    wrist_index=15 if side == "Left" else 16,
                    landmarks=tuple((point.x, point.y) for point in landmarks),
                )
            )
        self._last_result = GestureResult(
            gesture.name, gesture.confidence, len(result.hand_landmarks), tuple(hands)
        )
        return self._last_result

    def close(self) -> None:
        self._recognizer.close()

    def __enter__(self) -> "HandGestureTracker":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
