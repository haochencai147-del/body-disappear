from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Literal, Optional, Sequence

import cv2
import numpy as np

from tracking import MotionState, TrackedHand


@dataclass(frozen=True)
class MovementPhrase:
    phrase_id: int
    shape: np.ndarray
    rhythm: np.ndarray
    origin: str = "STREAM"
    source_ghost: Optional[int] = None


@dataclass(frozen=True)
class GeneratedScore:
    ghost_id: int
    form_source: int
    rhythm_source: int
    values: np.ndarray


@dataclass(frozen=True)
class LivingArchiveState:
    phrases: tuple[MovementPhrase, ...]
    current: np.ndarray
    generated: Optional[GeneratedScore]
    playhead: float
    mode: str


class LivingArchiveController:
    """Continuously recombine a rolling stream of embodied movement."""

    def __init__(
        self,
        fps: int = 30,
        phrase_seconds: float = 4.0,
        score_columns: int = 96,
        max_phrases: int = 8,
    ):
        self.fps = max(1, int(fps))
        self.phrase_frames = max(30, int(round(phrase_seconds * self.fps)))
        self.snapshot_frames = max(self.fps, self.phrase_frames // 2)
        self.score_columns = max(32, int(score_columns))
        self._phrases: Deque[MovementPhrase] = deque(maxlen=max_phrases)
        self._current: Deque[np.ndarray] = deque(maxlen=self.phrase_frames)
        self._next_phrase_id = 1
        self._next_ghost_id = 1
        self._generated: Optional[GeneratedScore] = None
        self._mode = "LIVE"
        self._frames_since_snapshot = 0
        self._playhead_index = 0

    @property
    def phrases(self) -> tuple[MovementPhrase, ...]:
        return tuple(self._phrases)

    def reset(self) -> None:
        self._phrases.clear()
        self._current.clear()
        self._next_phrase_id = 1
        self._next_ghost_id = 1
        self._generated = None
        self._mode = "LIVE"
        self._frames_since_snapshot = 0
        self._playhead_index = 0

    @staticmethod
    def _feature(points: Optional[np.ndarray], energy: float) -> Optional[np.ndarray]:
        if points is None or len(points) < 29:
            return None
        required = (11, 12, 15, 16, 23, 24, 27, 28)
        if any(points[joint, 2] <= 0.55 for joint in required):
            return None

        shoulder = (points[11, :2] + points[12, :2]) * 0.5
        hip = (points[23, :2] + points[24, :2]) * 0.5
        torso = max(float(np.linalg.norm(shoulder - hip)), 0.05)
        arm_open = float(
            np.linalg.norm(points[15, :2] - points[16, :2]) / (torso * 4.2)
        )
        leg_open = float(
            np.linalg.norm(points[27, :2] - points[28, :2]) / (torso * 2.8)
        )
        level = float(1.0 - np.clip(hip[1], 0.0, 1.0))
        rhythm = float(np.clip(energy / 0.85, 0.0, 1.0))
        return np.asarray(
            [
                np.clip(arm_open, 0.0, 1.0),
                level,
                np.clip(leg_open, 0.0, 1.0),
                rhythm,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _resample(values: np.ndarray, length: int) -> np.ndarray:
        if len(values) == 0:
            return np.zeros((length,) + values.shape[1:], dtype=np.float32)
        if len(values) == 1:
            return np.repeat(values, length, axis=0)
        source = np.linspace(0.0, 1.0, len(values), dtype=np.float32)
        target = np.linspace(0.0, 1.0, length, dtype=np.float32)
        if values.ndim == 1:
            return np.interp(target, source, values).astype(np.float32)
        channels = [
            np.interp(target, source, values[:, index])
            for index in range(values.shape[1])
        ]
        return np.column_stack(channels).astype(np.float32)

    def _generate_score(self) -> None:
        if len(self._phrases) < 2:
            self._generated = None
            return

        rhythm_phrase = self._phrases[-1]
        candidates = list(self._phrases)[:-1]
        latest_mean = np.mean(rhythm_phrase.shape, axis=0)
        form_phrase = max(
            candidates,
            key=lambda phrase: float(
                np.linalg.norm(np.mean(phrase.shape, axis=0) - latest_mean)
            ),
        )
        shape = self._resample(form_phrase.shape, self.score_columns)
        rhythm = self._resample(rhythm_phrase.rhythm, self.score_columns)
        self._generated = GeneratedScore(
            ghost_id=self._next_ghost_id,
            form_source=form_phrase.phrase_id,
            rhythm_source=rhythm_phrase.phrase_id,
            values=np.column_stack((shape, rhythm)).astype(np.float32),
        )
        self._next_ghost_id += 1
        self._playhead_index = 0

    def _store_phrase(
        self,
        data: np.ndarray,
        origin: str,
        source_ghost: Optional[int] = None,
    ) -> None:
        phrase = MovementPhrase(
            phrase_id=self._next_phrase_id,
            shape=data[:, :3].copy(),
            rhythm=data[:, 3].copy(),
            origin=origin,
            source_ghost=source_ghost,
        )
        self._phrases.append(phrase)
        self._next_phrase_id += 1

    def _snapshot_stream(self) -> None:
        """Archive the rolling stream without asking the performer to stop."""
        data = np.asarray(self._current, dtype=np.float32)
        if len(data) < self.phrase_frames:
            return

        if not self._phrases:
            # The first window already contains two consecutive histories, so
            # a proposal appears without two explicit recording tasks.
            midpoint = len(data) // 2
            self._store_phrase(data[:midpoint], origin="STREAM")
            self._store_phrase(data[midpoint:], origin="STREAM")
        else:
            source_ghost = self._generated.ghost_id if self._generated else None
            self._store_phrase(data.copy(), origin="STREAM", source_ghost=source_ghost)

        self._generate_score()

    def update(
        self,
        points: Optional[np.ndarray],
        energy: float,
        is_still: bool,
    ) -> LivingArchiveState:
        feature = self._feature(points, energy)

        if feature is not None:
            self._current.append(feature)
            self._frames_since_snapshot += 1
            if len(self._current) >= self.phrase_frames and (
                not self._phrases or self._frames_since_snapshot >= self.snapshot_frames
            ):
                self._snapshot_stream()
                self._frames_since_snapshot = 0

            if self._generated is None:
                self._mode = "LIVE"
            elif is_still or energy < 0.07:
                self._mode = "DRIFT"
            elif energy < 0.42:
                self._mode = "DIALOGUE"
            else:
                self._mode = "RUPTURE"
            self._playhead_index += 1
        else:
            self._mode = "SEARCHING"

        current = (
            np.asarray(self._current, dtype=np.float32)
            if self._current
            else np.empty((0, 4), dtype=np.float32)
        )
        playhead = 0.0
        if self._generated is not None:
            playhead = (self._playhead_index % self.score_columns) / max(
                self.score_columns - 1, 1
            )

        return LivingArchiveState(
            phrases=self.phrases,
            current=current,
            generated=self._generated,
            playhead=playhead,
            mode=self._mode,
        )


class LivingArchiveVisual:
    """Red is an unperformed proposal; white is the body's answer."""

    TRACKS = ("ARMS", "LEVEL", "LEGS", "PULSE")

    @staticmethod
    def _draw_curve(
        layer: np.ndarray,
        values: np.ndarray,
        left: int,
        right: int,
        top: int,
        bottom: int,
        color: tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        if len(values) < 2:
            return
        xs = np.linspace(left, right, len(values))
        ys = bottom - np.clip(values, 0.0, 1.0) * max(bottom - top, 1)
        points = np.column_stack((xs, ys)).astype(np.int32)
        cv2.polylines(layer, [points], False, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _mode_text(state: LivingArchiveState) -> tuple[str, tuple[int, int, int]]:
        if state.mode == "SEARCHING":
            return "SEARCHING FOR BODY", (110, 112, 120)
        if state.mode == "LIVE":
            return "LIVE MEMORY / KEEP MOVING", (150, 154, 164)
        if state.generated is None:
            return "BUILDING LIVE MEMORY", (110, 112, 120)
        ghost = f"G{state.generated.ghost_id:02d}"
        if state.mode == "DRIFT":
            return f"{ghost} / DRIFT", (70, 78, 238)
        if state.mode == "RUPTURE":
            return f"{ghost} / RUPTURE", (82, 88, 245)
        return f"{ghost} / DIALOGUE", (190, 194, 204)

    def render(self, width: int, height: int, state: LivingArchiveState) -> np.ndarray:
        layer = np.zeros((height, width, 3), dtype=np.uint8)
        margin = max(28, int(width * 0.045))
        right = width - margin

        for index in range(13):
            x = margin + int((right - margin) * index / 12)
            cv2.line(layer, (x, 54), (x, height - 34), (20, 20, 24), 1)
        cv2.putText(layer, "HELD / BODIES", (margin, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (184, 184, 190), 1, cv2.LINE_AA)
        cv2.putText(layer, f"ACTUAL {len(state.phrases):02d}", (right - 92, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (105, 105, 112), 1, cv2.LINE_AA)

        archive_top = 72
        archive_height = max(74, int(height * 0.22))
        rows = state.phrases[-5:]
        row_gap = max(14, archive_height // max(len(rows), 5))
        for row_index, phrase in enumerate(rows):
            y = archive_top + row_index * row_gap
            lineage = f"<-G{phrase.source_ghost:02d}" if phrase.source_ghost else ""
            label = f"P{phrase.phrase_id:02d}{lineage}"
            color = (125, 128, 138) if phrase.source_ghost else (95, 98, 108)
            cv2.putText(layer, label, (margin, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.31, color, 1, cv2.LINE_AA)
            rhythm = LivingArchiveController._resample(phrase.rhythm, 72)
            self._draw_curve(layer, rhythm, margin + 60, right, y - 7, y + 7, (72, 76, 88))

        score_top = archive_top + archive_height + 30
        score_bottom = height - 48
        track_gap = max(38, (score_bottom - score_top) // 4)
        plot_left = margin + 68

        if state.generated is not None:
            score = state.generated
            source = f"G{score.ghost_id:02d} = FORM P{score.form_source:02d} + PULSE P{score.rhythm_source:02d}"
            cv2.putText(layer, source, (margin, score_top - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 78, 238), 1, cv2.LINE_AA)
            proposal = score.values
        else:
            cv2.putText(layer, "BUILDING LIVE MEMORY", (margin, score_top - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 164, 174), 1, cv2.LINE_AA)
            proposal = np.empty((0, 4), dtype=np.float32)

        response = state.current if state.generated is not None else np.empty((0, 4), dtype=np.float32)

        for track, label in enumerate(self.TRACKS):
            top = score_top + track * track_gap
            bottom = min(score_bottom, top + track_gap - 12)
            cv2.putText(layer, label, (margin, bottom - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (92, 94, 102), 1, cv2.LINE_AA)
            cv2.line(layer, (plot_left, bottom), (right, bottom), (38, 38, 44), 1)
            if len(proposal) > 0:
                self._draw_curve(layer, proposal[:, track], plot_left, right, top, bottom, (65, 72, 232), 2)
            elif len(state.current) > 0:
                self._draw_curve(layer, state.current[:, track], plot_left, right, top, bottom, (165, 170, 180), 1)
            if len(response) > 1:
                self._draw_curve(layer, response[:, track], plot_left, right, top, bottom, (224, 226, 232), 2)

        if state.generated is not None:
            playhead_x = plot_left + int((right - plot_left) * state.playhead)
            cv2.line(layer, (playhead_x, score_top), (playhead_x, score_bottom), (225, 228, 235), 1, cv2.LINE_AA)
            cv2.circle(layer, (playhead_x, score_top - 7), 3, (70, 78, 238), -1, cv2.LINE_AA)

        mode_text, mode_color = self._mode_text(state)
        cv2.putText(layer, mode_text, (plot_left, height - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.33, mode_color, 1, cv2.LINE_AA)
        return layer


@dataclass
class BodyMemory:
    captured_frame: int
    pose: np.ndarray
    center: np.ndarray
    scale: float
    image: np.ndarray
    mask: np.ndarray
    match_frames: int = 0
    dissolve: float = 0.0
    has_been_left: bool = False
    visual_offset_x: float = 0.0
    visual_target_x: float = 0.0


@dataclass
class NodeTouchEvent:
    captured_frame: int
    node_index: int
    wrist_index: int
    wrist_speed: float
    silhouette: np.ndarray


@dataclass
class MotionScoreSample:
    captured_frame: int
    silhouette: np.ndarray


@dataclass
class RailContact:
    node_index: Optional[int] = None
    frames: int = 0
    speed: float = 0.0
    cooldown: int = 0
    release_position: Optional[tuple[float, float]] = None

    def clear(self) -> None:
        self.node_index = None
        self.frames = 0
        self.speed = 0.0


class ParticleBodyVisual:
    """Render the live performer and persistent, matchable body memories."""

    INITIAL_NODE = (0.28, 0.72)

    # BGR pairs applied to bright/dark local body texture. A new held body
    # advances to the next pair, making overlapping memories distinguishable.
    MEMORY_PALETTES = (
        ((28, 182, 42), (42, 48, 198)),   # green / red
        ((42, 48, 198), (28, 182, 42)),   # red / green
        ((198, 176, 28), (176, 42, 198)), # cyan / magenta
        ((34, 154, 224), (206, 78, 34)),  # amber / cobalt
    )

    CONNECTIONS = (
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
        (11, 23),
        (12, 24),
        (23, 24),
        (23, 25),
        (25, 27),
        (24, 26),
        (26, 28),
    )
    def __init__(
        self,
        on_node_touch: Optional[Callable[[int, Literal["left", "right"], float], None]] = None,
    ) -> None:
        self._on_node_touch = on_node_touch
        self._frame = 0
        self._hand_trails = {
            15: deque(maxlen=48),
            16: deque(maxlen=48),
        }
        self._hand_previous: dict[int, np.ndarray] = {}
        self._hand_speed = {15: 0.0, 16: 0.0}
        self._hand_time = {15: 0, 16: 0}
        self._room_trace: deque[np.ndarray] = deque(maxlen=240)
        self._video_history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=18)
        self._joint_previous: Optional[np.ndarray] = None
        self._joint_speed = np.zeros(33, dtype=np.float32)
        self._motion_trails = {
            15: deque(maxlen=54),
            16: deque(maxlen=54),
            27: deque(maxlen=54),
            28: deque(maxlen=54),
        }
        self._proximity = 0.0
        self._body_window: Optional[tuple[int, int, int, int]] = None
        self._current_body_mask = np.empty((0, 0), dtype=np.uint8)
        self._memory_anchors: deque[BodyMemory] = deque(maxlen=4)
        self._memory_state = "RECORDING MEMORY"
        self._memory_distance: Optional[float] = None
        self._nearest_memory: Optional[int] = None
        self._capture_armed = False
        self._gesture_name = "NO_HAND"
        self._gesture_frames = 0
        self._stable_gesture = "NO_HAND"
        self._capture_message_frames = 0
        self._ready_message_frames = 0
        self._capture_count = 0
        self._node_positions = [self.INITIAL_NODE]
        self._node_sequence = 0
        self._node_random = np.random.default_rng()
        self._rail_contacts = {15: RailContact(), 16: RailContact()}
        self._rail_capture_cooldown = 0
        self._last_rail_capture_frame: Optional[int] = None
        self._rail_message_frames = 0
        self._node_touch_events: deque[NodeTouchEvent] = deque(maxlen=20)
        self._motion_score_samples: deque[MotionScoreSample] = deque(maxlen=180)

    def reset(self) -> None:
        self._frame = 0
        for trail in self._hand_trails.values():
            trail.clear()
        self._hand_previous.clear()
        self._hand_speed = {15: 0.0, 16: 0.0}
        self._hand_time = {15: 0, 16: 0}
        self._room_trace.clear()
        self._video_history.clear()
        self._joint_previous = None
        self._joint_speed[:] = 0.0
        for trail in self._motion_trails.values():
            trail.clear()
        self._proximity = 0.0
        self._body_window = None
        self._current_body_mask = np.empty((0, 0), dtype=np.uint8)
        self._memory_anchors.clear()
        self._memory_state = "RECORDING MEMORY"
        self._memory_distance = None
        self._nearest_memory = None
        self._capture_armed = False
        self._gesture_name = "NO_HAND"
        self._gesture_frames = 0
        self._stable_gesture = "NO_HAND"
        self._capture_message_frames = 0
        self._ready_message_frames = 0
        self._capture_count = 0
        self._node_positions = [self.INITIAL_NODE]
        self._node_sequence = 0
        self._rail_contacts = {15: RailContact(), 16: RailContact()}
        self._rail_capture_cooldown = 0
        self._last_rail_capture_frame = None
        self._rail_message_frames = 0
        self._node_touch_events.clear()
        self._motion_score_samples.clear()

    @staticmethod
    def _put(
        image: np.ndarray,
        text: str,
        position: tuple[int, int],
        color: tuple[int, int, int],
        scale: float = 0.42,
    ) -> None:
        cv2.putText(
            image,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )

    def _camera_plate(
        self,
        frame: np.ndarray,
        width: int,
        height: int,
        mask: Optional[np.ndarray],
        points: Optional[np.ndarray],
        motion: MotionState,
    ) -> np.ndarray:
        """Reveal the camera only through one body-centred memory rectangle."""
        source = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        grey = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        grey = cv2.GaussianBlur(grey, (0, 0), 0.55)
        low, high = np.percentile(grey, (3.0, 97.0))
        if high - low > 8.0:
            grey = np.uint8(
                np.clip(
                    (grey.astype(np.float32) - low) * 255.0 / (high - low),
                    0,
                    255,
                )
            )
        grey = cv2.convertScaleAbs(grey, alpha=0.96, beta=-12)
        camera_mono = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        plate = np.zeros((height, width, 3), dtype=np.uint8)

        if mask is not None and float(np.max(mask)) > 0.35:
            body_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
            body_u8 = np.uint8(np.clip(body_mask * 255.0, 0, 255))
            body_u8 = cv2.GaussianBlur(body_u8, (0, 0), 1.2)
        else:
            body_u8 = np.zeros((height, width), dtype=np.uint8)

        # Use the skeleton when the segmentation mask is unavailable.
        if not np.any(body_u8 > 72) and points is not None and len(points) >= 29:
            torso = max(
                18,
                int(
                    np.linalg.norm(points[11, :2] - points[12, :2])
                    * width
                    * 0.46
                ),
            )
            for start, end in self.CONNECTIONS:
                if points[start, 2] < 0.35 or points[end, 2] < 0.35:
                    continue
                a = tuple(np.int32(points[start, :2] * (width, height)))
                b = tuple(np.int32(points[end, :2] * (width, height)))
                cv2.line(body_u8, a, b, 255, torso, cv2.LINE_AA)
            for landmark in (0, 11, 12, 23, 24):
                if points[landmark, 2] >= 0.35:
                    centre = tuple(np.int32(points[landmark, :2] * (width, height)))
                    cv2.circle(body_u8, centre, torso, 255, -1, cv2.LINE_AA)
            body_u8 = cv2.GaussianBlur(body_u8, (0, 0), 2.0)

        self._current_body_mask = body_u8.copy()

        if self._frame % 2 == 0:
            self._video_history.append((grey.copy(), body_u8.copy()))

        if np.any(body_u8 > 96):
            ys, xs = np.where(body_u8 > 96)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            body_height = max(y1 - y0, 1)
            body_width = max(x1 - x0, 1)
            self._proximity = float(
                np.clip((body_height / max(height, 1) - 0.24) / 0.68, 0.0, 1.0)
            )

            pad_x = int(body_width * (0.07 + self._proximity * 0.04))
            pad_y = int(body_height * 0.035)
            left = max(0, x0 - pad_x)
            right = min(width - 1, x1 + pad_x)
            top = max(43, y0 - pad_y)
            bottom = min(height - 1, y1 + pad_y)
            self._body_window = (left, top, right, bottom)
            plate[top : bottom + 1, left : right + 1] = camera_mono[
                top : bottom + 1, left : right + 1
            ]

            old_grey: Optional[np.ndarray] = None
            old_mask: Optional[np.ndarray] = None

            if len(self._video_history) >= 6:
                old_grey, old_mask = self._video_history[-6]
                shift = int(width * (0.018 + motion.travel_speed * 0.035))
                old_image = np.roll(old_grey, -shift, axis=1)
                old_alpha = np.roll(old_mask, -shift, axis=1).astype(np.float32) / 255.0
                old_alpha *= 0.14
                window_mask = np.zeros((height, width), dtype=np.float32)
                window_mask[top : bottom + 1, left : right + 1] = 1.0
                old_alpha *= window_mask
                echo = cv2.cvtColor(old_image, cv2.COLOR_GRAY2BGR).astype(np.float32)
                plate = np.uint8(
                    np.clip(
                        plate.astype(np.float32) * (1.0 - old_alpha[..., None])
                        + echo * old_alpha[..., None],
                        0,
                        255,
                    )
                )

                # Green marks new pixels; red marks pixels from the older frame.
                current_binary = body_u8 > 118
                old_binary = old_mask > 118
                temporal_delta = cv2.absdiff(grey, old_grey)
                occupied = current_binary | old_binary
                occupied_delta = temporal_delta[occupied]
                delta_threshold = (
                    float(np.percentile(occupied_delta, 76.0))
                    if occupied_delta.size
                    else 14.0
                )
                delta_threshold = max(delta_threshold, 10.0)
                brighter_now = grey.astype(np.int16) - old_grey.astype(np.int16) > delta_threshold
                brighter_before = old_grey.astype(np.int16) - grey.astype(np.int16) > delta_threshold
                emerged = np.uint8(
                    current_binary & (~old_binary | brighter_now)
                ) * 255
                departed = np.uint8(
                    old_binary & (~current_binary | brighter_before)
                ) * 255
                kernel = np.ones((3, 3), dtype=np.uint8)
                emerged = cv2.dilate(emerged, kernel, iterations=1)
                departed = cv2.dilate(departed, kernel, iterations=1)
                window_clip = np.zeros((height, width), dtype=np.uint8)
                window_clip[top : bottom + 1, left : right + 1] = 255
                emerged = cv2.bitwise_and(emerged, window_clip)
                departed = cv2.bitwise_and(departed, window_clip)

                sparse = temporal_delta > delta_threshold
                emerged = np.where(sparse, emerged, 0).astype(np.uint8)
                departed = np.where(sparse, departed, 0).astype(np.uint8)
                colour_layer = plate.copy()
                colour_layer[emerged > 0] = (28, 176, 42)
                colour_layer[departed > 0] = (42, 48, 184)
                colour_alpha = np.zeros((height, width), dtype=np.float32)
                colour_alpha[emerged > 0] = 0.68
                colour_alpha[departed > 0] = 0.62
                plate = np.uint8(
                    np.clip(
                        plate.astype(np.float32) * (1.0 - colour_alpha[..., None])
                        + colour_layer.astype(np.float32) * colour_alpha[..., None],
                        0,
                        255,
                    )
                )

            # Move the horizontal bands according to the body's motion.
            window_height = max(bottom - top + 1, 1)
            window_width = max(right - left + 1, 1)
            band_count = 15
            for band in range(band_count):
                y = top + int((band + 0.5) * window_height / band_count)
                thickness = 1 + ((band * 5 + self._frame) % 4)
                band_top = max(top, y - thickness)
                band_bottom = min(bottom + 1, y + thickness + 1)
                displacement = int(
                    np.sin(band * 1.67 + self._frame * 0.09)
                    * window_width
                    * (0.018 + min(motion.energy, 1.2) * 0.055)
                )
                if old_grey is not None and band % 3 == 1:
                    strip = cv2.cvtColor(
                        old_grey[band_top:band_bottom, left : right + 1],
                        cv2.COLOR_GRAY2BGR,
                    )
                else:
                    strip = plate[band_top:band_bottom, left : right + 1].copy()
                plate[band_top:band_bottom, left : right + 1] = np.roll(
                    strip, displacement, axis=1
                )
                cv2.line(
                    plate,
                    (left, y),
                    (right, y),
                    (58, 58, 58),
                    1,
                    cv2.LINE_AA,
                )

            # Vertical lines use body proximity and landmark depth.
            depth_mean = 0.0
            if points is not None and points.shape[1] > 3:
                visible = points[:, 2] > 0.42
                if np.any(visible):
                    depth_mean = float(np.mean(np.abs(points[visible, 3])))
            body_edge = cv2.Canny(body_u8, 48, 116)
            edge_columns = np.flatnonzero(
                np.count_nonzero(body_edge[top : bottom + 1], axis=0) > 0
            )
            edge_columns = edge_columns[(edge_columns >= left) & (edge_columns <= right)]
            if len(edge_columns) > 0:
                column_count = min(max(18, int(window_width / 14)), len(edge_columns))
                edge_indices = np.linspace(0, len(edge_columns) - 1, column_count).astype(int)
                columns = edge_columns[edge_indices]
            else:
                column_count = max(12, int(window_width / 18))
                columns = np.linspace(left, right, column_count).astype(int)
            for column, x_value in enumerate(columns):
                x = int(x_value)
                signal = float(
                    np.clip(
                        self._proximity * 0.65
                        + depth_mean * 1.4
                        + ((column * 17) % 11) / 40.0,
                        0.0,
                        1.0,
                    )
                )
                reach = int(window_height * (0.12 + signal * 0.55))
                centre_y = top + (column * 41 + self._frame * 2) % window_height
                sample_y = int(np.clip(centre_y, top, bottom))
                value = int(grey[sample_y, x])
                cv2.line(
                    plate,
                    (x, max(top, centre_y - reach)),
                    (x, min(bottom, centre_y + reach // 4)),
                    (value, value, value),
                    1,
                )

            # Draw contours at different mask confidence levels.
            contour_layer = np.zeros_like(plate)
            for threshold, value in ((70, 92), (118, 48), (170, 22), (218, 8)):
                binary = np.uint8(body_u8 > threshold) * 255
                contours, _ = cv2.findContours(
                    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
                    cv2.drawContours(
                        contour_layer,
                        contours,
                        -1,
                        (value, value, value),
                        1,
                        cv2.LINE_AA,
                    )
            contour_clip = np.zeros((height, width), dtype=np.uint8)
            contour_clip[top : bottom + 1, left : right + 1] = 255
            contour_pixels = (np.max(contour_layer, axis=2) > 0) & (contour_clip > 0)
            plate[contour_pixels] = contour_layer[contour_pixels]

            # Dark blocks follow body landmarks and lighten when they move.
            block_specs = (
                (0, 0.16, 0.24, 0.00, 0.00),
                (11, 0.34, 0.20, -0.08, 0.01),
                (12, 0.34, 0.20, 0.08, 0.01),
                (23, 0.62, 0.075, 0.00, 0.00),
                (27, 0.27, 0.36, -0.06, -0.04),
                (28, 0.27, 0.36, 0.06, -0.04),
            )
            for block, (landmark, width_ratio, height_ratio, x_bias, y_bias) in enumerate(
                block_specs
            ):
                if points is not None and points[landmark, 2] > 0.35:
                    cx = int(points[landmark, 0] * width + x_bias * window_width)
                    cy = int(points[landmark, 1] * height + y_bias * window_height)
                else:
                    cx = (left + right) // 2 + int(x_bias * window_width)
                    cy = top + int((block + 1) * window_height / 7.0)
                block_width = max(8, int(window_width * width_ratio))
                block_height = max(8, int(window_height * height_ratio))
                bx = int(np.clip(cx - block_width // 2, left, max(left, right - block_width + 1)))
                by = int(np.clip(cy - block_height // 2, top, max(top, bottom - block_height + 1)))
                speed = float(self._joint_speed[landmark])
                stillness = 1.0 - float(np.clip(speed / 0.34, 0.0, 1.0))
                alpha = 0.50 + stillness * 0.46
                region = plate[by : by + block_height, bx : bx + block_width]
                region[:] = np.uint8(region.astype(np.float32) * (1.0 - alpha))

                if speed > 0.035:
                    lip_height = max(2, int(block_height * 0.07))
                    shift = int(
                        np.sign(np.sin(self._frame * 0.07 + block))
                        * window_width
                        * np.clip(speed * 0.055, 0.012, 0.075)
                    )
                    sample_x = int(
                        np.clip(bx - shift, left, max(left, right - block_width + 1))
                    )
                    lip_y = int(np.clip(by + block_height // 2, top, bottom - lip_height + 1))
                    plate[lip_y : lip_y + lip_height, bx : bx + block_width] = plate[
                        lip_y : lip_y + lip_height,
                        sample_x : sample_x + block_width,
                    ]

            edge = int(76 + self._proximity * 86)
            cv2.rectangle(plate, (left, top), (right, bottom), (edge, edge, edge), 1)
        else:
            self._proximity *= 0.9
            self._body_window = None
        return plate

    def _draw_motion_geometry(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
        points: Optional[np.ndarray],
    ) -> None:
        if points is None or len(points) < 29:
            return
        visible = points[:, 2] > 0.42
        if np.count_nonzero(visible) < 8:
            return

        current = points[:, :2].copy()
        if self._joint_previous is not None and len(self._joint_previous) == len(current):
            raw_speed = np.linalg.norm(current - self._joint_previous, axis=1) * 30.0
            self._joint_speed += 0.24 * (raw_speed - self._joint_speed)
        self._joint_previous = current

        for landmark, trail in self._motion_trails.items():
            if landmark < len(points) and points[landmark, 2] > 0.42:
                trail.append(points[landmark, :2].copy())

        grey = (132, 132, 132)
        blue = (205, 56, 8)
        key_joints = (11, 12, 15, 16, 23, 24, 27, 28)

        # Horizontal lines get longer as joints move faster.
        for landmark in key_joints:
            if points[landmark, 2] < 0.42:
                continue
            x = int(points[landmark, 0] * width)
            y = int(points[landmark, 1] * height)
            speed = float(self._joint_speed[landmark])
            reach = int(width * np.clip(0.025 + speed * 0.14, 0.025, 0.34))
            intensity = int(np.clip(78 + speed * 210, 78, 205))
            color = (intensity, intensity, intensity)
            cv2.line(
                canvas,
                (max(0, x - reach), y),
                (min(width - 1, x + reach), y),
                color,
                1,
                cv2.LINE_AA,
            )
            if speed > 0.09:
                cv2.line(
                    canvas,
                    (max(0, x - int(reach * 0.7)), y + 3),
                    (min(width - 1, x + int(reach * 0.7)), y + 3),
                    blue,
                    1,
                    cv2.LINE_AA,
                )

        # Vertical lines encode depth. MediaPipe z is used when available;
        # otherwise the body-size proximity estimate drives their length.
        for landmark in key_joints:
            if points[landmark, 2] < 0.42:
                continue
            x = int(points[landmark, 0] * width)
            y = int(points[landmark, 1] * height)
            depth = abs(float(points[landmark, 3])) if points.shape[1] > 3 else 0.0
            depth_signal = float(np.clip(depth * 1.8 + self._proximity * 0.55, 0.0, 1.0))
            reach = int(height * (0.035 + depth_signal * 0.28))
            cv2.line(
                canvas,
                (x, max(42, y - reach)),
                (x, min(height - 1, y + int(reach * 0.28))),
                grey,
                1,
                cv2.LINE_AA,
            )

        for landmark, trail in self._motion_trails.items():
            if len(trail) < 2:
                continue
            pixels = np.asarray(
                [(point[0] * width, point[1] * height) for point in trail],
                dtype=np.int32,
            )
            for index in range(1, len(pixels)):
                age = index / max(len(pixels) - 1, 1)
                value = int(38 + age * 130)
                color = (value, value, value) if landmark in (27, 28) else (
                    int(90 + age * 115),
                    int(36 + age * 28),
                    8,
                )
                cv2.line(
                    canvas,
                    tuple(pixels[index - 1]),
                    tuple(pixels[index]),
                    color,
                    1,
                    cv2.LINE_AA,
                )

        metrics = (
            ("PROX", self._proximity, 12),
            ("L.VEL", float(self._joint_speed[15]), 15),
            ("R.VEL", float(self._joint_speed[16]), 16),
            ("SPAN", float(np.linalg.norm(points[15, :2] - points[16, :2])), 24),
        )
        for index, (label, metric, landmark) in enumerate(metrics):
            x = int(
                np.clip(
                    points[landmark, 0] * width + width * (0.085 + 0.018 * (index % 2)),
                    16,
                    width - 205,
                )
            )
            y = int(
                np.clip(points[landmark, 1] * height - 14 + index * 7, 54, height - 24)
            )
            self._put(canvas, f"{label} {metric:.6f}", (x, y), blue, 0.48)

    def _draw_hand_data(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
        points: Optional[np.ndarray],
        show_visuals: bool = False,
    ) -> None:
        """Draw a live data trail emitted by each visible wrist."""
        if points is None or len(points) <= 16:
            return

        for wrist, name, side in ((15, "L", -1), (16, "R", 1)):
            if points[wrist, 2] < 0.55:
                self._hand_previous.pop(wrist, None)
                continue

            normalised = points[wrist, :2].astype(np.float32)
            pixel = np.asarray(
                (normalised[0] * width, normalised[1] * height), dtype=np.float32
            )
            previous = self._hand_previous.get(wrist)
            instant_speed = 0.0
            if previous is not None:
                # Normalised screen distance per second at the target 30 fps.
                instant_speed = float(np.linalg.norm(normalised - previous) * 30.0)
            self._hand_speed[wrist] = (
                self._hand_speed[wrist] * 0.72 + instant_speed * 0.28
            )
            self._hand_previous[wrist] = normalised.copy()
            self._hand_time[wrist] += 1
            self._hand_trails[wrist].append(pixel)

            if not show_visuals:
                continue

            trail = self._hand_trails[wrist]
            for index in range(1, len(trail)):
                age = index / max(len(trail) - 1, 1)
                color = (
                    int(105 + 140 * age),
                    int(38 + 45 * age),
                    int(30 + 35 * age),
                )
                a = tuple(np.int32(trail[index - 1]))
                b = tuple(np.int32(trail[index]))
                cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)

            x, y = np.int32(pixel)
            speed = self._hand_speed[wrist]
            radius = int(np.clip(5 + speed * 9, 5, 18))
            cv2.circle(canvas, (x, y), radius, (242, 70, 55), 1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), 3, (225, 230, 232), -1, cv2.LINE_AA)

            # Fast hands shed a deterministic spray, making velocity legible
            # without turning the data overlay into a graph.
            particle_count = int(np.clip(speed * 12, 0, 16))
            for particle in range(particle_count):
                phase = self._frame * 0.31 + particle * 2.399 + wrist
                distance = radius + 3 + (particle % 5) * 3
                px = int(x + np.cos(phase) * distance)
                py = int(y + np.sin(phase) * distance)
                if 0 <= px < width and 0 <= py < height:
                    cv2.circle(canvas, (px, py), 1, (225, 62, 48), -1, cv2.LINE_AA)

            text_x = x + 18 if side > 0 else x - 154
            text_x = int(np.clip(text_x, 8, max(8, width - 150)))
            text_y = int(np.clip(y - 18, 30, height - 28))
            elapsed = self._hand_time[wrist] / 30.0
            self._put(
                canvas,
                f"{name}  T {elapsed:05.1f}s  V {speed:04.2f}",
                (text_x, text_y),
                (205, 210, 218),
                0.31,
            )
            self._put(
                canvas,
                f"X {normalised[0]:.2f}  Y {normalised[1]:.2f}",
                (text_x, text_y + 14),
                (102, 108, 122),
                0.27,
            )

    @staticmethod
    def _body_scale(points: np.ndarray) -> float:
        key = np.asarray((0, 11, 12, 15, 16, 23, 24, 27, 28), dtype=np.int32)
        visible = key[points[key, 2] > 0.35]
        if len(visible) < 4:
            return 0.0
        span = np.ptp(points[visible, :2], axis=0)
        return float(np.linalg.norm(span))

    @classmethod
    def _pose_similarity(cls, current: np.ndarray, captured: np.ndarray) -> float:
        similarities: list[float] = []
        for start, end in cls.CONNECTIONS:
            if current[start, 2] < 0.35 or current[end, 2] < 0.35:
                continue
            if captured[start, 2] < 0.35 or captured[end, 2] < 0.35:
                continue
            current_bone = current[end, :2] - current[start, :2]
            captured_bone = captured[end, :2] - captured[start, :2]
            current_length = float(np.linalg.norm(current_bone))
            captured_length = float(np.linalg.norm(captured_bone))
            if current_length < 1e-5 or captured_length < 1e-5:
                continue
            cosine = float(
                np.dot(current_bone, captured_bone)
                / (current_length * captured_length)
            )
            similarities.append((float(np.clip(cosine, -1.0, 1.0)) + 1.0) * 0.5)
        return float(np.mean(similarities)) if similarities else 0.0

    def _capture_memory(
        self,
        canvas: np.ndarray,
        points: np.ndarray,
        center: np.ndarray,
        target_center_x: Optional[float] = None,
    ) -> bool:
        mask = self._current_body_mask
        if mask.shape != canvas.shape[:2] or not np.any(mask > 48):
            return False
        image = canvas.copy()
        bright_color, dark_color = self.MEMORY_PALETTES[
            self._capture_count % len(self.MEMORY_PALETTES)
        ]

        # Chromatic registration marks make the held body distinct from the
        # live grey performer while remaining derived from its real boundary.
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        local_mean = cv2.GaussianBlur(grey, (0, 0), 5.5)
        local_contrast = grey.astype(np.int16) - local_mean.astype(np.int16)
        body_pixels = mask > 96
        contrast_values = np.abs(local_contrast[body_pixels])
        contrast_threshold = (
            max(7.0, float(np.percentile(contrast_values, 68.0)))
            if contrast_values.size
            else 7.0
        )
        bright_detail = body_pixels & (local_contrast > contrast_threshold)
        dark_detail = body_pixels & (local_contrast < -contrast_threshold)
        image[bright_detail] = (
            image[bright_detail].astype(np.float32) * 0.38
            + np.asarray(bright_color, dtype=np.float32) * 0.62
        ).astype(np.uint8)
        image[dark_detail] = (
            image[dark_detail].astype(np.float32) * 0.38
            + np.asarray(dark_color, dtype=np.float32) * 0.62
        ).astype(np.uint8)

        edge = cv2.Canny(mask, 48, 118)
        leading_edge = np.roll(edge, -3, axis=1) > 0
        trailing_edge = np.roll(edge, 3, axis=1) > 0
        image[leading_edge] = (
            image[leading_edge].astype(np.float32) * 0.35
            + np.asarray(bright_color, dtype=np.float32) * 0.65
        ).astype(np.uint8)
        image[trailing_edge] = (
            image[trailing_edge].astype(np.float32) * 0.35
            + np.asarray(dark_color, dtype=np.float32) * 0.65
        ).astype(np.uint8)

        captured_pose = points.copy()
        captured_center = center.copy()
        target_offset_x = 0.0
        if target_center_x is not None:
            target_offset_x = float(target_center_x - captured_center[0])
            captured_pose[:, 0] += target_offset_x
            captured_center[0] += target_offset_x

        self._memory_anchors.append(
            BodyMemory(
                captured_frame=self._frame,
                pose=captured_pose,
                center=captured_center,
                scale=self._body_scale(points),
                image=image,
                mask=mask.copy(),
                visual_target_x=target_offset_x,
            )
        )
        self._capture_count += 1
        return True

    def _record_node_touch(
        self,
        node_index: int,
        wrist_index: int,
        side: Literal["left", "right"],
        contact_speed: float,
    ) -> None:
        mask = self._current_body_mask
        if mask.size == 0:
            return
        silhouette = self._score_silhouette(mask)
        if silhouette.size == 0:
            return
        self._node_touch_events.append(
            NodeTouchEvent(
                captured_frame=self._frame,
                node_index=node_index,
                wrist_index=wrist_index,
                wrist_speed=float(self._hand_speed[wrist_index]),
                silhouette=silhouette,
            )
        )
        self._motion_score_samples.append(
            MotionScoreSample(
                captured_frame=self._frame,
                silhouette=silhouette,
            )
        )
        if self._on_node_touch is not None:
            self._on_node_touch(node_index, side, contact_speed)

    @staticmethod
    def _score_silhouette(mask: np.ndarray, target_height: int = 72) -> np.ndarray:
        if mask.size == 0:
            return np.empty((0, 0), dtype=np.uint8)
        y, x = np.where(mask > 64)
        if not len(x) or not len(y):
            return np.empty((0, 0), dtype=np.uint8)
        pad = 3
        left = max(0, int(np.min(x)) - pad)
        right = min(mask.shape[1], int(np.max(x)) + pad + 1)
        top = max(0, int(np.min(y)) - pad)
        bottom = min(mask.shape[0], int(np.max(y)) + pad + 1)
        crop = mask[top:bottom, left:right]
        source_h, source_w = crop.shape[:2]
        target_width = max(
            8,
            min(76, int(target_height * source_w / max(source_h, 1))),
        )
        return cv2.resize(
            crop,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

    def _rail_node_positions(self, width: int, height: int) -> list[tuple[int, int]]:
        return self._both_rail_node_positions(width, height)

    def _both_rail_node_positions(
        self,
        width: int,
        height: int,
    ) -> list[tuple[int, int]]:
        return [(int(x * width), int(y * height)) for x, y in self._node_positions]

    def _touch_node_position(self, width: int, height: int) -> tuple[int, int]:
        return self._both_rail_node_positions(width, height)[0]

    def _relocate_node(
        self,
        wrist: int,
        speed: float,
        points: np.ndarray,
        width: int,
        height: int,
    ) -> None:
        center = np.mean(points[[23, 24], :2], axis=0)
        direction = points[wrist, :2] - center if points[wrist, 2] >= 0.55 else 0.0
        target = np.clip(center + direction * (0.4 + 0.3 * min(speed, 1.0)), 0.0, 1.0)
        candidates = self._node_random.uniform(
            (0.06, 0.10), (0.94, 0.90), size=(160, 2)
        ) * 0.7 + target * 0.3
        candidates = np.clip(candidates, (0.06, 0.10), (0.94, 0.90))
        scale = np.array((width, height))
        existing = np.asarray([self._node_positions[0]]) * scale
        distances = np.linalg.norm(candidates[:, None, :] * scale - existing, axis=2)
        clearance = np.min(distances, axis=1)
        touch_radius = max(26.0, min(width, height) * 0.055)
        suitable = np.flatnonzero(clearance >= touch_radius * 2.0)
        choice = int(suitable[0]) if len(suitable) else int(np.argmax(clearance))
        self._node_positions[0] = tuple(candidates[choice])

    def _update_touch_rail(
        self,
        points: Optional[np.ndarray],
        live_canvas: np.ndarray,
        width: int,
        height: int,
        hands: Sequence[TrackedHand],
    ) -> None:
        if self._rail_capture_cooldown > 0:
            self._rail_capture_cooldown -= 1
        for contact in self._rail_contacts.values():
            if contact.cooldown > 0:
                contact.cooldown -= 1
        if self._rail_message_frames > 0:
            self._rail_message_frames -= 1

        if points is None or len(points) < 25:
            for contact in self._rail_contacts.values():
                contact.clear()
            return

        visible_hips = points[23, 2] > 0.4 and points[24, 2] > 0.4
        visible_pose = int(np.count_nonzero(points[:, 2] > 0.45)) >= 12
        nodes = self._both_rail_node_positions(width, height)
        touch_radius = max(26.0, min(width, height) * 0.055)
        nearest: dict[int, tuple[float, int]] = {}
        hand_hulls: dict[int, np.ndarray] = {}
        for hand in hands:
            if hand.wrist_index not in self._rail_contacts or len(hand.landmarks) < 3:
                continue
            hand_pixels = np.asarray(hand.landmarks[1:], dtype=np.float32) * (width, height)
            if len(hand_pixels) < 3 or not np.isfinite(hand_pixels).all():
                continue
            hull = cv2.convexHull(hand_pixels.astype(np.float32))
            hand_hulls[hand.wrist_index] = hull
            for index, node in enumerate(nodes):
                distance = max(0.0, -cv2.pointPolygonTest(hull, node, True))
                if hand.wrist_index not in nearest or distance < nearest[hand.wrist_index][0]:
                    nearest[hand.wrist_index] = (distance, index)

        ready: list[tuple[int, int, RailContact]] = []
        for wrist, contact in self._rail_contacts.items():
            if contact.release_position is not None:
                hull = hand_hulls.get(wrist)
                if hull is None:
                    contact.clear()
                    continue
                old_x, old_y = contact.release_position
                old_node = (int(old_x * width), int(old_y * height))
                if cv2.pointPolygonTest(hull, old_node, True) >= -touch_radius:
                    contact.clear()
                    continue
                contact.release_position = None
            candidate = nearest.get(wrist)
            if candidate is None or candidate[0] > touch_radius:
                contact.clear()
                continue
            node_index = candidate[1]
            if contact.node_index != node_index:
                contact.clear()
            contact.node_index = node_index
            contact.frames += 1
            if points[wrist, 2] >= 0.55:
                contact.speed = max(contact.speed, self._hand_speed[wrist])
            if contact.frames >= 3 and contact.cooldown <= 0:
                ready.append((wrist, node_index, contact))

        if ready and visible_hips and visible_pose:
            center = np.mean(points[[23, 24], :2], axis=0).astype(np.float32)
            side: Literal["left", "right"] = (
                "left" if self._node_sequence % 2 == 0 else "right"
            )
            recent_capture = (
                self._last_rail_capture_frame is not None
                and self._frame - self._last_rail_capture_frame <= 3
            )
            if recent_capture:
                captured = (
                    self._current_body_mask.shape == live_canvas.shape[:2]
                    and bool(np.any(self._current_body_mask > 64))
                )
            else:
                archive_x = (
                    0.17 + 0.065 * (self._capture_count % 3)
                    if side == "left"
                    else 0.83 - 0.065 * (self._capture_count % 3)
                )
                captured = self._capture_memory(
                    live_canvas,
                    points,
                    center,
                    target_center_x=archive_x,
                )
                if captured:
                    self._last_rail_capture_frame = self._frame
            if captured:
                for wrist, node_index, contact in ready:
                    self._record_node_touch(0, wrist, side, contact.speed)
                    x, y = nodes[node_index]
                    contact.release_position = (x / width, y / height)
                    contact.clear()
                    contact.cooldown = 18
                self._relocate_node(
                    ready[0][0],
                    ready[0][2].speed,
                    points,
                    width,
                    height,
                )
                self._node_sequence += 1
                self._rail_capture_cooldown = 18
                self._rail_message_frames = 28
                self._memory_state = "BODY SENT TO LEFT ARCHIVE"

    def _draw_touch_rail(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
    ) -> None:
        nodes = self._both_rail_node_positions(width, height)
        if not nodes:
            return
        wrist_speed = max(self._hand_speed.values())
        tail = int(np.clip(8 + wrist_speed * width * 0.11, 8, width * 0.12))
        size = max(10, int(min(width, height) * 0.024))
        thickness = max(2, min(3, round(min(width, height) / 360)))
        active_nodes = {
            contact.node_index for contact in self._rail_contacts.values()
            if contact.node_index is not None
        }
        for index, (node_x, node_y) in enumerate(nodes):
            active = index in active_nodes
            direction = 1 if node_x < width * 0.5 else -1
            cv2.line(
                canvas,
                (node_x, node_y),
                (node_x + direction * tail, node_y),
                (92, 94, 102),
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                canvas,
                (node_x - size, node_y - size),
                (node_x + size, node_y + size),
                (35, 65, 255) if active else (225, 225, 230),
                -1 if active else thickness,
                cv2.LINE_AA,
            )

        for node_index in active_nodes:
            node_x, node_y = nodes[node_index]
            radius = max(size + 6, int(min(width, height) * 0.035))
            cv2.circle(
                canvas,
                (node_x, node_y),
                radius,
                (30, 55, 215),
                thickness,
                cv2.LINE_AA,
            )

    def _draw_node_touch_score(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
    ) -> None:
        if not self._motion_score_samples:
            return

        score_height = max(92, int(height * 0.24))
        top = height - score_height - 8
        bottom = height - 8
        left = max(18, int(width * 0.04))
        playhead_x = width - left - 8
        score_layer = np.zeros_like(canvas)
        cv2.rectangle(
            score_layer,
            (left, top),
            (width - left, bottom),
            (12, 12, 14),
            -1,
        )

        baseline = bottom - 8
        cv2.line(
            score_layer,
            (left, baseline),
            (width - left, baseline),
            (46, 47, 52),
            1,
            cv2.LINE_AA,
        )

        scroll_per_frame = max(1.8, width / 520.0)
        available_height = score_height - 27
        for sample in self._motion_score_samples:
            age = self._frame - sample.captured_frame
            x = int(playhead_x - age * scroll_per_frame)
            silhouette = sample.silhouette
            if x + silhouette.shape[1] < left:
                continue
            source_h, source_w = silhouette.shape[:2]
            target_h = available_height
            target_w = max(5, int(target_h * source_w / max(source_h, 1)))
            glyph = cv2.resize(silhouette, (target_w, target_h), interpolation=cv2.INTER_AREA)
            # Recent bodies are brighter. Older bodies stay legible instead of
            # fading away; they disappear only after travelling off the left.
            value = int(np.clip(104 + 60 * (1.0 - age / 900.0), 92, 164))
            glyph = np.uint8(glyph.astype(np.float32) * (value / 255.0))
            glyph_top = top + 14
            glyph_left = x - target_w
            glyph_right = min(width - left, glyph_left + target_w)
            if glyph_left < left:
                glyph = glyph[:, left - glyph_left :]
                glyph_left = left
            if glyph_right <= glyph_left or glyph.size == 0:
                continue
            glyph = glyph[:, : glyph_right - glyph_left]
            region = score_layer[
                glyph_top : glyph_top + target_h,
                glyph_left:glyph_right,
            ]
            glyph_rgb = np.repeat(glyph[..., None], 3, axis=2)
            glyph_alpha = np.clip(glyph.astype(np.float32) / 255.0, 0.0, 1.0)[..., None]
            np.copyto(
                region,
                np.uint8(
                    region.astype(np.float32) * (1.0 - glyph_alpha)
                    + glyph_rgb.astype(np.float32) * glyph_alpha
                ),
                where=np.repeat(glyph[..., None] > 36, 3, axis=2),
            )

        # Node contacts ride inside the same scrolling time axis. They do not
        # replace the body stream; they mark exactly when a node was touched.
        for event in self._node_touch_events:
            age = self._frame - event.captured_frame
            x = int(playhead_x - age * scroll_per_frame)
            if x < left or x > width - left:
                continue
            hand_direction = -1 if event.wrist_index == 15 else 1
            marker_y = top + 12 + int(
                event.node_index * max(1, (score_height - 32) / 6.0)
            )
            speed_tail = int(np.clip(5 + event.wrist_speed * 6.0, 5, 20))
            cv2.line(
                score_layer,
                (x, top + 4),
                (x, bottom - 4),
                (34, 40, 174),
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                score_layer,
                (x - 3, marker_y - 3),
                (x + 3, marker_y + 3),
                (40, 48, 232),
                -1,
                cv2.LINE_AA,
            )
            cv2.line(
                score_layer,
                (x, marker_y),
                (x + hand_direction * speed_tail, marker_y),
                (40, 48, 232),
                1,
                cv2.LINE_AA,
            )
            self._put(
                score_layer,
                str(event.node_index + 1),
                (x + 5, top + 12),
                (50, 58, 214),
                0.23,
            )

        cv2.line(
            score_layer,
            (playhead_x, top),
            (playhead_x, bottom),
            (48, 54, 224),
            1,
            cv2.LINE_AA,
        )
        self._put(
            score_layer,
            "LIVE BODY / TIME SCORE",
            (left + 3, top - 7),
            (116, 118, 126),
            0.26,
        )
        cv2.addWeighted(canvas, 1.0, score_layer, 0.78, 0.0, dst=canvas)

    def _update_room_trace(
        self,
        points: Optional[np.ndarray],
        motion: MotionState,
        gesture: str,
        canvas: np.ndarray,
    ) -> None:
        if points is None or len(points) < 25:
            return
        if points[23, 2] < 0.5 or points[24, 2] < 0.5:
            return
        center = np.mean(points[[23, 24], :2], axis=0).astype(np.float32)
        if not self._room_trace or np.linalg.norm(center - self._room_trace[-1]) > 0.002:
            self._room_trace.append(center)

        if gesture == self._gesture_name:
            self._gesture_frames += 1
        else:
            self._gesture_name = gesture
            self._gesture_frames = 1

        if self._gesture_frames >= 3 and gesture != self._stable_gesture:
            self._stable_gesture = gesture
            if gesture == "OPEN_PALM":
                self._capture_armed = True
                self._ready_message_frames = 18
            elif (
                gesture == "CLOSED_FIST"
                and self._capture_armed
                and self._rail_capture_cooldown <= 0
            ):
                self._capture_memory(canvas, points, center)
                self._capture_armed = False
                self._capture_message_frames = 24
                self._ready_message_frames = 0

        for memory in self._memory_anchors:
            memory.visual_offset_x += (
                memory.visual_target_x - memory.visual_offset_x
            ) * 0.16
            if abs(memory.visual_target_x - memory.visual_offset_x) < 0.001:
                memory.visual_offset_x = memory.visual_target_x
            distance = float(np.linalg.norm(center - memory.center))
            if distance > 0.14:
                memory.has_been_left = True
            if memory.dissolve > 0.0:
                memory.dissolve = min(1.0, memory.dissolve + 1.0 / 42.0)

        if any(memory.dissolve >= 1.0 for memory in self._memory_anchors):
            self._memory_anchors = deque(
                (memory for memory in self._memory_anchors if memory.dissolve < 1.0),
                maxlen=4,
            )

        old_memories = [
            (index, memory)
            for index, memory in enumerate(self._memory_anchors)
            if self._frame - memory.captured_frame >= 18 and memory.dissolve <= 0.0
        ]
        if old_memories:
            distances = [
                float(np.linalg.norm(center - memory.center))
                for _index, memory in old_memories
            ]
            nearest_offset = int(np.argmin(distances))
            nearest_index = old_memories[nearest_offset][0]
            nearest_memory = old_memories[nearest_offset][1]
            nearest_distance = distances[nearest_offset]
            change = 0.0
            if self._nearest_memory == nearest_index and self._memory_distance is not None:
                change = nearest_distance - self._memory_distance

            current_scale = self._body_scale(points)
            scale_error = abs(
                np.log(
                    max(current_scale, 1e-4)
                    / max(nearest_memory.scale, 1e-4)
                )
            )
            pose_similarity = self._pose_similarity(points, nearest_memory.pose)
            matching = (
                nearest_memory.has_been_left
                and nearest_distance < 0.075
                and scale_error < 0.23
                and pose_similarity > 0.91
                and gesture != "CLOSED_FIST"
            )
            if matching:
                nearest_memory.match_frames += 1
                if nearest_memory.match_frames >= 24:
                    nearest_memory.dissolve = 0.001
                    self._memory_state = "MEMORY RELEASING"
                else:
                    self._memory_state = "HOLD THE MATCH"
            else:
                nearest_memory.match_frames = max(0, nearest_memory.match_frames - 2)
                if nearest_distance < 0.075:
                    self._memory_state = "MATCH THE HELD BODY"
                elif change < -0.0015:
                    self._memory_state = "RETURN TO THE HELD BODY"
                elif change > 0.0015:
                    self._memory_state = "MOVING AWAY FROM MEMORY"
                elif motion.is_still:
                    self._memory_state = "MEMORY IS WAITING"
                else:
                    self._memory_state = "FIND A HELD BODY"
            self._nearest_memory = nearest_index
            self._memory_distance = nearest_distance
        else:
            releasing = any(memory.dissolve > 0.0 for memory in self._memory_anchors)
            self._memory_state = (
                "MEMORY RELEASING" if releasing else "OPEN PALM THEN FIST TO HOLD A BODY"
            )
            self._nearest_memory = None
            self._memory_distance = None

        if self._rail_message_frames > 0:
            self._memory_state = "BODY SENT TO LEFT ARCHIVE"
        elif self._capture_message_frames > 0:
            self._capture_message_frames -= 1
            self._memory_state = "BODY HELD IN PLACE"
        elif self._ready_message_frames > 0:
            self._ready_message_frames -= 1
            self._memory_state = "READY — CLOSE YOUR FIST"
        elif self._stable_gesture == "CLOSED_FIST":
            self._memory_state = "OPEN YOUR HAND TO ARM THE NEXT MEMORY"

    def _draw_room_trace(self, canvas: np.ndarray, width: int, height: int) -> None:
        if len(self._room_trace) < 2:
            return
        trace = np.asarray(self._room_trace, dtype=np.float32)
        pixels = np.column_stack((trace[:, 0] * width, trace[:, 1] * height)).astype(
            np.int32
        )
        for index in range(1, len(pixels)):
            age = index / max(len(pixels) - 1, 1)
            value = int(12 + 62 * age)
            cv2.line(
                canvas,
                tuple(pixels[index - 1]),
                tuple(pixels[index]),
                (value, value, value + 3),
                1,
                cv2.LINE_AA,
            )
        for index in range(1, len(pixels) - 1):
            before = pixels[index] - pixels[index - 1]
            after = pixels[index + 1] - pixels[index]
            if before[0] * after[0] < 0 and abs(before[0] - after[0]) > 3:
                cv2.circle(canvas, tuple(pixels[index]), 3, (98, 100, 106), -1)

    def _draw_memory_anchors(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
    ) -> None:
        if not self._memory_anchors:
            return
        yy, xx = np.indices((height, width), dtype=np.int32)
        static_pattern = ((xx * 37 + yy * 17) % 101).astype(np.float32) / 100.0
        for index, memory in enumerate(self._memory_anchors):
            if memory.image.shape != canvas.shape or memory.mask.shape != (height, width):
                continue
            shift_x = int(memory.visual_offset_x * width)
            transform = np.float32(((1.0, 0.0, shift_x), (0.0, 1.0, 0.0)))
            memory_image = cv2.warpAffine(
                memory.image,
                transform,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            memory_mask = cv2.warpAffine(
                memory.mask,
                transform,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            highlighted = index == self._nearest_memory and memory.dissolve <= 0.0
            match_amount = float(np.clip(memory.match_frames / 24.0, 0.0, 1.0))
            grey_amount = max(match_amount, memory.dissolve)
            grey = cv2.cvtColor(memory_image, cv2.COLOR_BGR2GRAY)
            grey_image = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
            display = np.uint8(
                np.clip(
                    memory_image.astype(np.float32) * (1.0 - grey_amount)
                    + grey_image.astype(np.float32) * grey_amount,
                    0,
                    255,
                )
            )
            # Held bodies occupy the middle depth plane: slightly darker and
            # softer than the live camera body that will be composited above.
            depth_value = 0.74 + match_amount * 0.16 + (0.08 if highlighted else 0.0)
            display = np.uint8(display.astype(np.float32) * depth_value)
            alpha = memory_mask.astype(np.float32) / 255.0 * (
                0.84 if highlighted else 0.78
            )
            if memory.dissolve > 0.0:
                alpha *= static_pattern > memory.dissolve
            canvas[:] = np.uint8(
                np.clip(
                    canvas.astype(np.float32) * (1.0 - alpha[..., None])
                    + display.astype(np.float32) * alpha[..., None],
                    0,
                    255,
                )
            )
            if highlighted:
                contours, _ = cv2.findContours(
                    np.uint8(memory_mask > 92) * 255,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(
                    canvas,
                    sorted(contours, key=cv2.contourArea, reverse=True)[:2],
                    -1,
                    (116, 118, 124),
                    1,
                    cv2.LINE_AA,
                )

    def _draw_dissolve_particles(
        self,
        canvas: np.ndarray,
        width: int,
        height: int,
    ) -> None:
        dissolving = [memory for memory in self._memory_anchors if memory.dissolve > 0.0]
        if not dissolving:
            return

        yy, xx = np.indices((height, width), dtype=np.int32)
        static_pattern = ((xx * 37 + yy * 17) % 101).astype(np.float32) / 100.0
        particle_layer = np.zeros_like(canvas)
        for memory in dissolving:
            shift_x = int(memory.visual_offset_x * width)
            transform = np.float32(((1.0, 0.0, shift_x), (0.0, 1.0, 0.0)))
            memory_mask = cv2.warpAffine(
                memory.mask,
                transform,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            edge = cv2.Canny(memory_mask, 48, 118)
            emission = cv2.dilate(edge, np.ones((3, 3), dtype=np.uint8), iterations=1)
            joint_radius = max(5, int(min(width, height) * 0.026))
            for landmark in (11, 12, 15, 16):
                if memory.pose[landmark, 2] > 0.35:
                    joint = tuple(
                        np.int32(memory.pose[landmark, :2] * (width, height))
                    )
                    cv2.circle(emission, joint, joint_radius, 255, -1, cv2.LINE_AA)

            band = (
                (static_pattern <= memory.dissolve)
                & (static_pattern > max(0.0, memory.dissolve - 0.075))
                & (emission > 0)
            )
            source_y, source_x = np.where(band)
            if len(source_x) == 0:
                continue
            keep_step = max(1, len(source_x) // 720 + 1)
            source_x = source_x[::keep_step]
            source_y = source_y[::keep_step]

            center_x = float(memory.center[0] * width)
            center_y = float(memory.center[1] * height)
            direction_x = source_x.astype(np.float32) - center_x
            direction_y = source_y.astype(np.float32) - center_y
            length = np.maximum(np.hypot(direction_x, direction_y), 1.0)
            travel = min(width, height) * (0.03 + memory.dissolve * 0.18)
            target_x = np.int32(source_x + direction_x / length * travel)
            target_y = np.int32(
                source_y + direction_y / length * travel - memory.dissolve * height * 0.055
            )
            valid = (
                (target_x >= 0)
                & (target_x < width)
                & (target_y >= 43)
                & (target_y < height)
            )
            target_x = target_x[valid]
            target_y = target_y[valid]
            if self._current_body_mask.shape == (height, width) and len(target_x) > 0:
                outside_live = self._current_body_mask[target_y, target_x] < 68
                target_x = target_x[outside_live]
                target_y = target_y[outside_live]
            particle_layer[target_y, target_x] = (126, 126, 132)

        particle_layer = cv2.dilate(
            particle_layer, np.ones((2, 2), dtype=np.uint8), iterations=1
        )
        halo = cv2.GaussianBlur(particle_layer, (0, 0), 1.4)
        cv2.addWeighted(canvas, 1.0, halo, 0.34, 0.0, dst=canvas)
        cv2.add(canvas, particle_layer, dst=canvas)

    def _draw_status_bar(self, canvas: np.ndarray, width: int) -> None:
        bar_height = 42
        overlay = canvas.copy()
        value = 222 if float(np.mean(canvas[: max(1, bar_height)])) > 105 else 22
        cv2.rectangle(overlay, (0, 0), (width, bar_height), (value, value, value), -1)
        cv2.addWeighted(overlay, 0.26, canvas, 0.74, 0.0, dst=canvas)
        capture_active = (
            self._gesture_name == "CLOSED_FIST"
            or any(contact.node_index is not None for contact in self._rail_contacts.values())
        )
        accent = (35, 42, 232) if capture_active else (190, 52, 10)
        cv2.line(canvas, (0, bar_height - 1), (width, bar_height - 1), accent, 2)
        text = self._memory_state
        scale = 0.39
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
        self._put(
            canvas,
            text,
            ((width - text_size[0]) // 2, 27),
            accent,
            scale,
        )

    def render(
        self,
        frame: np.ndarray,
        width: int,
        height: int,
        mask: Optional[np.ndarray],
        points: Optional[np.ndarray],
        motion: MotionState,
        gesture: str = "NO_HAND",
        show_interface: bool = False,
        hands: Sequence[TrackedHand] = (),
    ) -> np.ndarray:
        self._frame += 1
        live_canvas = self._camera_plate(frame, width, height, mask, points, motion)
        canvas = np.zeros_like(live_canvas)

        mask_detected = mask is not None and float(np.max(mask)) > 0.48
        pose_detected = (
            points is not None
            and len(points) >= 29
            and np.count_nonzero(points[:, 2] > 0.35) >= 8
        )

        hand_layer = np.zeros_like(live_canvas)
        self._draw_hand_data(
            hand_layer,
            width,
            height,
            points,
            show_visuals=show_interface,
        )
        self._update_touch_rail(points, live_canvas, width, height, hands)
        self._update_room_trace(points, motion, gesture, live_canvas)
        self._draw_room_trace(canvas, width, height)
        self._draw_memory_anchors(canvas, width, height)

        # Depth order: room trace -> held bodies -> live camera body. The live
        # rectangle is translucent outside the segmentation mask but fully
        # opaque on the performer's present body.
        if self._body_window is not None:
            left, top, right, bottom = self._body_window
            live_alpha = np.zeros((height, width), dtype=np.float32)
            live_alpha[top : bottom + 1, left : right + 1] = 0.58
            if self._current_body_mask.shape == (height, width):
                body_alpha = self._current_body_mask.astype(np.float32) / 255.0
                live_alpha = np.maximum(live_alpha, body_alpha)
            canvas = np.uint8(
                np.clip(
                    canvas.astype(np.float32) * (1.0 - live_alpha[..., None])
                    + live_canvas.astype(np.float32) * live_alpha[..., None],
                    0,
                    255,
                )
            )
        else:
            cv2.add(canvas, live_canvas, dst=canvas)

        geometry = np.zeros_like(canvas)
        self._draw_motion_geometry(geometry, width, height, points)
        if self._body_window is not None:
            left, top, right, bottom = self._body_window
            canvas[top : bottom + 1, left : right + 1] = cv2.add(
                canvas[top : bottom + 1, left : right + 1],
                geometry[top : bottom + 1, left : right + 1],
            )
        else:
            cv2.add(canvas, geometry, dst=canvas)

        self._draw_dissolve_particles(canvas, width, height)
        # The accumulated node score is a separate foreground record, like a
        # live notation panel, so the present body cannot obscure its history.
        self._draw_node_touch_score(canvas, width, height)
        self._draw_touch_rail(canvas, width, height)
        cv2.add(canvas, hand_layer, dst=canvas)

        self._draw_status_bar(canvas, width)

        margin = max(24, int(width * 0.035))
        if show_interface:
            self._put(canvas, "HELD / BODIES", (margin, 83), (170, 174, 182), 0.45)
            self._put(
                canvas,
                f"MOVE / {motion.action}",
                (width - margin - 190, 83),
                (184, 188, 198),
                0.35,
            )
            self._put(
                canvas,
                "ROOM TRACE  /  "
                + ("MEMORY ACTIVE" if self._memory_anchors else "MEMORY EMPTY"),
                (width - margin - 250, 105),
                (82, 86, 96),
                0.29,
            )

        if not mask_detected and not pose_detected:
            self._put(
                canvas,
                "NO BODY DETECTED / STEP BACK AND SHOW YOUR FULL BODY",
                (margin, height // 2),
                (65, 78, 235),
                0.5,
            )
            self._put(
                canvas,
                "PRESS M TO CHECK THE BODY MASK",
                (margin, height // 2 + 30),
                (105, 108, 118),
                0.38,
            )
        return canvas


class StageRenderer:
    """Render the live body, movement score, or mask view."""

    def __init__(
        self,
        on_node_touch: Optional[Callable[[int, Literal["left", "right"], float], None]] = None,
    ):
        self._archive = LivingArchiveController()
        self._visual = LivingArchiveVisual()
        self._particles = ParticleBodyVisual(on_node_touch=on_node_touch)
        self.state: Optional[LivingArchiveState] = None
        self.debug = False
        self.mask_view = False
        self.score_view = False
        self.interface = False

    def reset(self) -> None:
        self._archive.reset()
        self._particles.reset()
        self.state = None

    @staticmethod
    def _points(landmarks: Optional[Sequence]) -> Optional[np.ndarray]:
        if not landmarks:
            return None
        return np.asarray(
            [
                [
                    point.x,
                    point.y,
                    point.visibility,
                    getattr(point, "z", 0.0),
                ]
                for point in landmarks
            ],
            dtype=np.float32,
        )

    def render(
        self,
        frame: np.ndarray,
        landmarks: Optional[Sequence],
        mask: Optional[np.ndarray],
        motion: MotionState,
        fps: float,
        gesture: str = "NO_HAND",
        hands: Sequence[TrackedHand] = (),
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        points = self._points(landmarks)
        self.state = self._archive.update(
            points,
            motion.energy,
            motion.is_still,
        )

        if self.mask_view:
            if mask is None:
                mono = np.zeros((height, width), dtype=np.uint8)
            else:
                resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
                mono = np.uint8(np.clip(resized, 0.0, 1.0) * 255)
            output = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
        elif self.score_view:
            output = self._visual.render(width, height, self.state)
        else:
            output = self._particles.render(
                frame,
                width,
                height,
                mask,
                points,
                motion,
                gesture,
                self.interface,
                hands,
            )

        if self.debug:
            movement = "STILL" if motion.is_still else "MOVING"
            phrases = len(self.state.phrases)
            status = f"{self.state.mode}  {movement} / {motion.action}  ENERGY {motion.energy:.3f}  ACTUAL {phrases:02d}  FPS {fps:.1f}"
            cv2.rectangle(output, (18, height - 43), (width - 18, height - 12), (5, 5, 7), -1)
            cv2.putText(
                output,
                status,
                (28, height - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (145, 148, 158),
                1,
                cv2.LINE_AA,
            )
        return output
