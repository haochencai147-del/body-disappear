import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from audio import TouchSounds
from main import set_window_background
from tracking import (
    HandGestureTracker,
    MotionAnalyzer,
    MotionState,
    PoseContinuityFilter,
    TrackedHand,
)
from visuals import LivingArchiveController, LivingArchiveVisual, StageRenderer


class WindowBackgroundTests(unittest.TestCase):
    def test_macos_background_is_black_and_resizes_with_window(self):
        window = MagicMock()
        window.title.return_value = "stage"
        appkit = SimpleNamespace(
            NSApplication=MagicMock(),
            NSBox=MagicMock(),
            NSBoxCustom=1,
            NSColor=MagicMock(),
            NSNoBorder=0,
            NSViewHeightSizable=2,
            NSViewWidthSizable=4,
            NSWindowBelow=-1,
        )
        appkit.NSApplication.sharedApplication.return_value.windows.return_value = [window]
        with patch("main.platform.system", return_value="Darwin"), patch.dict(
            "sys.modules", {"AppKit": appkit}
        ):
            set_window_background("stage")

        view = window.contentView.return_value
        background = appkit.NSBox.alloc.return_value.initWithFrame_.return_value
        background.setFillColor_.assert_called_once_with(appkit.NSColor.blackColor.return_value)
        background.setAutoresizingMask_.assert_called_once_with(6)
        view.addSubview_positioned_relativeTo_.assert_called_once_with(background, -1, None)

    def test_macos_finds_opencv_window_with_non_ascii_title(self):
        window = MagicMock()
        window.title.return_value = "Held Bodies ‚Äî Choreographic Archive"
        appkit = SimpleNamespace(
            NSApplication=MagicMock(), NSBox=MagicMock(), NSBoxCustom=1,
            NSColor=MagicMock(), NSNoBorder=0, NSViewHeightSizable=2,
            NSViewWidthSizable=4, NSWindowBelow=-1,
        )
        appkit.NSApplication.sharedApplication.return_value.windows.return_value = [window]
        with patch("main.platform.system", return_value="Darwin"), patch.dict(
            "sys.modules", {"AppKit": appkit}
        ):
            set_window_background("Held Bodies — Choreographic Archive")
        window.contentView.return_value.addSubview_positioned_relativeTo_.assert_called_once()

    def test_missing_macos_window_is_reported(self):
        appkit = SimpleNamespace(
            NSApplication=MagicMock(), NSBox=MagicMock(), NSBoxCustom=1,
            NSColor=MagicMock(), NSNoBorder=0, NSViewHeightSizable=2,
            NSViewWidthSizable=4, NSWindowBelow=-1,
        )
        appkit.NSApplication.sharedApplication.return_value.windows.return_value = []
        with patch("main.platform.system", return_value="Darwin"), patch.dict(
            "sys.modules", {"AppKit": appkit}
        ):
            with self.assertRaisesRegex(RuntimeError, "Could not find window"):
                set_window_background("stage")


class TouchSoundsTests(unittest.TestCase):
    def test_notes_play_once_and_then_fall_silent(self):
        sounds = TouchSounds()
        block = np.zeros((4096, 1), dtype=np.float32)
        sounds._render_audio(block, len(block), None, None)
        self.assertFalse(np.any(block))

        sounds.play(0, "right", 0.0)
        sounds._render_audio(block, len(block), None, None)
        self.assertGreater(float(np.max(np.abs(block))), 0.01)
        for _ in range(65):
            sounds._render_audio(block, len(block), None, None)
        self.assertFalse(np.any(block))

    def test_both_sides_sustain_for_seconds_and_fade_out(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                sounds = TouchSounds()
                sounds.play(3, side, 0.0)
                block = np.zeros((int(6.0 * sounds._sample_rate), 1), dtype=np.float32)
                sounds._render_audio(block, len(block), None, None)

                def rms(start, end):
                    samples = block[int(start * sounds._sample_rate):
                                    int(end * sounds._sample_rate), 0]
                    return float(np.sqrt(np.mean(samples ** 2)))

                self.assertGreater(rms(2.0, 2.5), 0.01)
                self.assertGreater(rms(4.0, 4.5), 0.001)
                self.assertLess(rms(5.0, 5.4), rms(3.0, 3.4) * 0.15)
                self.assertEqual(rms(5.6, 6.0), 0.0)

    def test_new_touch_overlaps_the_previous_sustained_sound(self):
        sounds = TouchSounds()
        sounds.play(6, "left", 0.0)
        first = np.zeros((int(3.0 * sounds._sample_rate), 1), dtype=np.float32)
        sounds._render_audio(first, len(first), None, None)
        sounds.play(2, "right", 0.0)
        overlap = np.zeros((int(0.2 * sounds._sample_rate), 1), dtype=np.float32)
        sounds._render_audio(overlap, len(overlap), None, None)

        fresh = TouchSounds()
        fresh.play(2, "right", 0.0)
        alone = np.zeros_like(overlap)
        fresh._render_audio(alone, len(alone), None, None)
        self.assertGreater(float(np.max(np.abs(first[-4410:]))), 0.01)
        self.assertGreater(float(np.max(np.abs(overlap - alone))), 0.005)

    def test_different_heights_produce_different_pitches(self):
        def pitch(index, side):
            sounds = TouchSounds()
            sounds.play(index, side, 0.0)
            block = np.zeros((8192, 1), dtype=np.float32)
            sounds._render_audio(block, len(block), None, None)
            return int(np.argmax(np.abs(np.fft.rfft(block[:, 0]))))

        for side in ("left", "right"):
            self.assertGreater(pitch(0, side), pitch(6, side))

    def test_touch_creates_a_rhythmic_arpeggio(self):
        sounds = TouchSounds()
        sounds.play(6, "right", 0.0)
        block = np.zeros((int(1.7 * sounds._sample_rate), 1), dtype=np.float32)
        sounds._render_audio(block, len(block), None, None)

        def energy_at(start, frequency):
            size = int(0.10 * sounds._sample_rate)
            samples = block[int(start * sounds._sample_rate):][:size, 0]
            phase = np.arange(size) / sounds._sample_rate
            return abs(np.sum(samples * np.hanning(size) * np.exp(-2j * np.pi * frequency * phase)))

        fifth = 261.63 * 2 ** (7 / 12)
        octave = 261.63 * 2
        self.assertGreater(energy_at(0.27, fifth), energy_at(0.12, fifth) * 3)
        self.assertGreater(energy_at(0.52, octave), energy_at(0.40, octave) * 3)

    def test_overlapping_touches_mix_without_exceeding_output_range(self):
        sounds = TouchSounds()
        for index in range(7):
            sounds.play(index, "left" if index % 2 else "right", 0.8)
        block = np.zeros((44100, 1), dtype=np.float32)
        sounds._render_audio(block, len(block), None, None)
        self.assertGreater(float(np.max(np.abs(block))), 0.1)
        self.assertTrue(np.all(np.isfinite(block)))
        self.assertLessEqual(float(np.max(np.abs(block))), 1.0)

    def test_phrase_is_continuous_across_audio_blocks(self):
        whole = TouchSounds()
        split = TouchSounds()
        whole.play(2, "left", 0.8)
        split.play(2, "left", 0.8)
        expected = np.zeros((260000, 1), dtype=np.float32)
        whole._render_audio(expected, len(expected), None, None)
        first = np.zeros((7000, 1), dtype=np.float32)
        second = np.zeros((253000, 1), dtype=np.float32)
        split._render_audio(first, len(first), None, None)
        split._render_audio(second, len(second), None, None)
        np.testing.assert_array_equal(np.concatenate((first, second)), expected)

    def test_sides_produce_bass_rhythm_and_melody(self):
        sounds = TouchSounds()
        def render(side):
            sounds.play(6, side, 0.0)
            block = np.zeros((8192, 1), dtype=np.float32)
            sounds._render_audio(block, len(block), None, None)
            return block[:, 0]

        left = render("left")
        # Use a fresh player so the right side is not mixed with the left.
        sounds = TouchSounds()
        right = render("right")
        self.assertLess(
            np.argmax(np.abs(np.fft.rfft(left))),
            np.argmax(np.abs(np.fft.rfft(right))) / 2,
        )

    def test_left_touch_plays_a_short_bass_rhythm(self):
        sounds = TouchSounds()
        sounds.play(6, "left", 0.0)
        block = np.zeros((int(1.2 * sounds._sample_rate), 1), dtype=np.float32)
        sounds._render_audio(block, len(block), None, None)

        def peak(start, end):
            return float(np.max(np.abs(block[
                int(start * sounds._sample_rate):int(end * sounds._sample_rate)
            ])))

        self.assertGreater(peak(0.0, 0.1), 0.05)
        self.assertGreater(peak(0.75, 0.85), peak(0.6, 0.7) * 1.5)

    def test_speed_changes_timbre_not_only_volume(self):
        def render(speed):
            sounds = TouchSounds()
            sounds.play(6, "right", speed)
            block = np.zeros((8192, 1), dtype=np.float32)
            sounds._render_audio(block, len(block), None, None)
            return block[:, 0]

        slow, fast = render(0.0), render(1.5)
        self.assertGreater(np.linalg.norm(fast), np.linalg.norm(slow))
        self.assertLess(abs(float(np.dot(slow, fast))) / (
            np.linalg.norm(slow) * np.linalg.norm(fast)
        ), 0.99)

    def test_invalid_touch_data_is_rejected(self):
        sounds = TouchSounds()
        for speed in (-1.0, float("nan"), float("inf")):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                sounds.play(0, "right", speed)

    def test_stream_is_started_and_closed(self):
        with patch("audio.sd.OutputStream") as stream_type:
            with TouchSounds():
                stream_type.return_value.start.assert_called_once()
            stream_type.return_value.close.assert_called_once()


def archive_pose(open_amount: float, level: float) -> np.ndarray:
    points = np.zeros((33, 3), dtype=np.float32)
    points[:, 0] = 0.5
    points[:, 1] = level
    points[:, 2] = 1.0
    points[11, :2] = (0.45, level - 0.18)
    points[12, :2] = (0.55, level - 0.18)
    points[23, :2] = (0.47, level)
    points[24, :2] = (0.53, level)
    points[15, :2] = (0.5 - open_amount, level - 0.05)
    points[16, :2] = (0.5 + open_amount, level - 0.05)
    points[27, :2] = (0.5 - open_amount * 0.45, min(0.95, level + 0.3))
    points[28, :2] = (0.5 + open_amount * 0.45, min(0.95, level + 0.3))
    return points


def store_phrase(
    controller: LivingArchiveController,
    open_amount: float,
    energy: float,
) -> None:
    for index in range(22):
        controller.update(
            archive_pose(open_amount + index * 0.001, 0.58 - index * 0.002),
            energy + (index % 4) * 0.02,
            is_still=False,
        )
    for _ in range(3):
        controller.update(archive_pose(open_amount, 0.54), 0.0, is_still=True)


class LivingArchiveControllerTests(unittest.TestCase):
    def make_controller(self) -> LivingArchiveController:
        return LivingArchiveController(
            fps=10,
            phrase_seconds=3.0,
            score_columns=48,
        )

    def seed_archive(self, controller: LivingArchiveController):
        state = None
        for index in range(controller.phrase_frames):
            state = controller.update(
                archive_pose(0.08 + index * 0.006, 0.6 - index * 0.002),
                0.18 + (index % 4) * 0.03,
                is_still=False,
            )
        return state

    def test_continuous_motion_creates_a_proposal_without_a_pause(self):
        controller = self.make_controller()
        state = self.seed_archive(controller)

        self.assertEqual(len(state.phrases), 2)
        self.assertIsNotNone(state.generated)
        self.assertEqual(state.generated.ghost_id, 1)
        self.assertEqual(state.generated.rhythm_source, 2)
        self.assertEqual(state.generated.values.shape, (48, 4))
        self.assertEqual(state.mode, "DIALOGUE")

    def test_live_relationship_switches_with_current_energy(self):
        controller = self.make_controller()
        self.seed_archive(controller)

        state = controller.update(archive_pose(0.2, 0.55), 0.0, is_still=True)
        self.assertEqual(state.mode, "DRIFT")
        state = controller.update(archive_pose(0.2, 0.55), 0.2, is_still=False)
        self.assertEqual(state.mode, "DIALOGUE")
        state = controller.update(archive_pose(0.2, 0.55), 0.8, is_still=False)
        self.assertEqual(state.mode, "RUPTURE")

    def test_archive_refreshes_automatically_during_motion(self):
        controller = self.make_controller()
        self.seed_archive(controller)

        for index in range(controller.snapshot_frames):
            state = controller.update(
                archive_pose(0.3 - index * 0.003, 0.54), 0.3, is_still=False
            )

        self.assertEqual(len(state.phrases), 3)
        self.assertEqual(state.generated.ghost_id, 2)
        self.assertEqual(state.phrases[-1].origin, "STREAM")
        self.assertEqual(state.phrases[-1].source_ghost, 1)

    def test_visual_is_an_abstract_score_not_a_camera_frame(self):
        controller = self.make_controller()
        state = self.seed_archive(controller)

        output = LivingArchiveVisual().render(640, 360, state)

        self.assertEqual(output.shape, (360, 640, 3))
        self.assertGreater(int(output.max()), 0)
        # Generated form tracks use a red-dominant code colour in BGR.
        red_dominant = output[:, :, 2] > output[:, :, 0] + 40
        self.assertGreater(int(np.count_nonzero(red_dominant)), 20)

    def test_reset_clears_the_archive(self):
        controller = self.make_controller()
        store_phrase(controller, open_amount=0.1, energy=0.2)
        controller.reset()

        self.assertEqual(controller.phrases, tuple())
        state = controller.update(archive_pose(0.1, 0.55), 0.1, is_still=False)
        self.assertEqual(state.mode, "LIVE")


def landmarks(x: float):
    return [SimpleNamespace(x=x, y=0.5, visibility=1.0) for _ in range(33)]


def full_pose(center: float = 0.5, arm_open: float = 0.15):
    points = [SimpleNamespace(x=center, y=0.5, z=0.0, visibility=1.0) for _ in range(33)]
    points[11] = SimpleNamespace(x=center - 0.05, y=0.32, z=0.0, visibility=1.0)
    points[12] = SimpleNamespace(x=center + 0.05, y=0.32, z=0.0, visibility=1.0)
    points[15] = SimpleNamespace(x=center - arm_open, y=0.45, z=0.0, visibility=1.0)
    points[16] = SimpleNamespace(x=center + arm_open, y=0.45, z=0.0, visibility=1.0)
    points[23] = SimpleNamespace(x=center - 0.03, y=0.5, z=0.0, visibility=1.0)
    points[24] = SimpleNamespace(x=center + 0.03, y=0.5, z=0.0, visibility=1.0)
    return points


class MotionAnalyzerTests(unittest.TestCase):
    def test_first_frame_has_no_motion(self):
        analyzer = MotionAnalyzer()
        state = analyzer.update(landmarks(0.4), 1.0)
        self.assertEqual(state.energy, 0.0)
        self.assertTrue(state.is_still)

    def test_displacement_produces_motion(self):
        analyzer = MotionAnalyzer(smoothing=1.0)
        analyzer.update(landmarks(0.4), 1.0)
        state = analyzer.update(landmarks(0.5), 1.1)
        self.assertGreater(state.energy, 0.5)
        self.assertFalse(state.is_still)

    def test_reset_discards_previous_pose(self):
        analyzer = MotionAnalyzer(smoothing=1.0)
        analyzer.update(landmarks(0.3), 1.0)
        analyzer.reset()
        state = analyzer.update(landmarks(0.8), 2.0)
        self.assertEqual(state.energy, 0.0)

    def test_room_travel_is_separated_from_local_gesture(self):
        analyzer = MotionAnalyzer(smoothing=1.0)
        now = 1.0
        analyzer.update(full_pose(0.30), now)
        state = None
        for index in range(1, 10):
            now += 0.1
            state = analyzer.update(full_pose(0.30 + index * 0.025), now)

        self.assertEqual(state.action, "TRAVELLING")
        self.assertGreater(state.travel_speed, 0.13)

    def test_wide_arm_motion_builds_expanding_action(self):
        analyzer = MotionAnalyzer(smoothing=1.0)
        now = 1.0
        analyzer.update(full_pose(arm_open=0.12), now)
        state = None
        for index in range(1, 10):
            now += 0.1
            amount = 0.27 if index % 2 else 0.31
            state = analyzer.update(full_pose(arm_open=amount), now)

        self.assertEqual(state.action, "EXPANDING")
        self.assertLess(state.travel_speed, 0.05)


def renderer_pose(open_amount: float = 0.15, level: float = 0.58):
    points = [SimpleNamespace(x=0.5, y=level, visibility=1.0) for _ in range(33)]
    points[11] = SimpleNamespace(x=0.45, y=level - 0.18, visibility=1.0)
    points[12] = SimpleNamespace(x=0.55, y=level - 0.18, visibility=1.0)
    points[23] = SimpleNamespace(x=0.47, y=level, visibility=1.0)
    points[24] = SimpleNamespace(x=0.53, y=level, visibility=1.0)
    points[15] = SimpleNamespace(x=0.5 - open_amount, y=level - 0.05, visibility=1.0)
    points[16] = SimpleNamespace(x=0.5 + open_amount, y=level - 0.05, visibility=1.0)
    points[27] = SimpleNamespace(x=0.5 - open_amount * 0.45, y=0.88, visibility=1.0)
    points[28] = SimpleNamespace(x=0.5 + open_amount * 0.45, y=0.88, visibility=1.0)
    return points


class StageRendererTests(unittest.TestCase):
    def test_renderer_builds_a_score_from_the_continuous_stream(self):
        renderer = StageRenderer()
        frame = np.zeros((120, 180, 3), dtype=np.uint8)
        mask = np.zeros((120, 180), dtype=np.float32)
        moving = MotionState(energy=0.4, is_still=False)

        for index in range(120):
            open_amount = 0.10 + 0.18 * (index / 119)
            output = renderer.render(frame, renderer_pose(open_amount), mask, moving, 30.0)

        self.assertEqual(len(renderer.state.phrases), 2)
        self.assertIsNotNone(renderer.state.generated)
        self.assertGreater(int(output.max()), 0)

    def test_mask_view_is_available_for_calibration(self):
        renderer = StageRenderer()
        renderer.mask_view = True
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        mask = np.zeros((60, 80), dtype=np.float32)
        mask[10:50, 25:55] = 1.0

        output = renderer.render(
            frame, renderer_pose(), mask, MotionState(energy=0.0, is_still=True), 30.0
        )
        self.assertEqual(int(output[30, 40, 0]), 255)
        self.assertEqual(int(output[0, 0, 0]), 0)

    def test_visible_wrists_emit_live_position_and_speed_data(self):
        renderer = StageRenderer()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        motion = MotionState(energy=0.4, is_still=False)

        renderer.render(frame, renderer_pose(0.10), None, motion, 30.0)
        output = renderer.render(frame, renderer_pose(0.28), None, motion, 30.0)

        self.assertEqual(len(renderer._particles._hand_trails[15]), 2)
        self.assertGreater(renderer._particles._hand_speed[15], 0.0)
        self.assertGreater(int(output.max()), 0)

    def test_motion_score_does_not_record_when_the_body_is_not_detected(self):
        renderer = StageRenderer()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        motion = MotionState(energy=0.0, is_still=True)

        for _ in range(30):
            renderer.render(frame, None, None, motion, 30.0)

        self.assertEqual(len(renderer._particles._motion_score_samples), 0)

    def test_open_palm_does_not_capture_a_body_memory(self):
        renderer = StageRenderer()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        motion = MotionState(energy=0.1, is_still=False)

        for _ in range(45):
            renderer.render(
                frame,
                renderer_pose(0.02),
                None,
                motion,
                30.0,
                gesture="OPEN_PALM",
            )

        self.assertEqual(len(renderer._particles._memory_anchors), 0)

    def test_touch_node_stays_still_until_touched(self):
        renderer = StageRenderer()
        first = renderer._particles._touch_node_position(1280, 720)

        for _ in range(40):
            renderer._particles._frame += 1

        second = renderer._particles._touch_node_position(1280, 720)
        self.assertEqual(first, second)

    def test_node_relocation_uses_body_and_stays_clear_of_old_position(self):
        positions = []
        for center_x in (0.25, 0.75):
            visual = StageRenderer()._particles
            visual._node_random = np.random.default_rng(42)
            points = np.zeros((33, 3), dtype=np.float32)
            points[[23, 24]] = (center_x, 0.55, 1.0)
            points[15] = (center_x + 0.1, 0.4, 1.0)
            before = visual._touch_node_position(1280, 720)
            visual._relocate_node(15, 0.5, points, 1280, 720)
            after = visual._touch_node_position(1280, 720)
            self.assertNotEqual(after, before)
            self.assertTrue(0.06 <= after[0] / 1280 <= 0.94)
            self.assertTrue(0.10 <= after[1] / 720 <= 0.90)
            self.assertGreaterEqual(
                np.linalg.norm(np.subtract(after, before)), 2 * 720 * .055 - 2
            )
            positions.append(after)
        self.assertNotEqual(positions[0], positions[1])

    def test_node_relocation_uses_contact_direction_and_speed(self):
        positions = []
        for wrist_x, speed in ((0.3, 0.0), (0.7, 0.0), (0.7, 1.0)):
            visual = StageRenderer()._particles
            visual._node_random = np.random.default_rng(42)
            points = np.zeros((33, 3), dtype=np.float32)
            points[[23, 24]] = (0.5, 0.55, 1.0)
            points[15] = (wrist_x, 0.4, 1.0)
            visual._relocate_node(15, speed, points, 1280, 720)
            positions.append(visual._touch_node_position(1280, 720))
        self.assertNotEqual(positions[0], positions[1])
        self.assertNotEqual(positions[1], positions[2])

    def test_one_touch_node_is_large_bright_and_highlights(self):
        visual = StageRenderer()._particles
        width, height = 1280, 720
        x, y = visual._touch_node_position(width, height)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        visual._draw_touch_rail(canvas, width, height)

        region = canvas[y - 28:y + 29, x - 28:x + 29]
        bright_y, bright_x = np.where(np.min(region, axis=2) >= 200)
        self.assertGreaterEqual(int(np.ptp(bright_x)), 30)
        self.assertGreaterEqual(int(np.ptp(bright_y)), 30)
        canvas[y - 30:y + 31, x - 30:x + 31] = 0
        self.assertFalse(np.any(canvas))

        visual._rail_contacts[15].node_index = visual._node_sequence
        canvas.fill(0)
        visual._draw_touch_rail(canvas, width, height)
        self.assertGreater(int(canvas[y, x, 2]), 200)
        self.assertGreater(int(canvas[y - 25, x, 2]), 150)
        self.assertLess(int(canvas[y - 25, x, 0]), 100)

    def test_hand_touching_a_rail_node_sends_the_body_left(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False, action="GESTURING")

        self.assertEqual(len(renderer._particles._motion_score_samples), 0)
        for _ in range(12):
            current = renderer_pose(0.02)
            node_x, node_y = renderer._particles._touch_node_position(320, 240)
            x, y = node_x / 320.0, node_y / 240.0
            hand = TrackedHand(15, ((x - 0.2, y), (x - 0.01, y - 0.01),
                                    (x + 0.01, y - 0.01), (x, y + 0.01)))
            renderer.render(
                frame,
                current,
                None,
                motion,
                30.0,
                gesture="NO_HAND",
                hands=(hand,),
            )

        self.assertEqual(len(renderer._particles._memory_anchors), 1)
        self.assertEqual(len(renderer._particles._node_touch_events), 1)
        self.assertEqual(len(renderer._particles._motion_score_samples), 1)
        self.assertEqual(sounds, [(0, "left", 0.0)])
        memory = renderer._particles._memory_anchors[0]
        self.assertLess(memory.visual_target_x, 0.0)
        self.assertLess(float(memory.center[0]), 0.3)
        event = renderer._particles._node_touch_events[0]
        self.assertEqual(event.node_index, 0)
        self.assertIn(event.wrist_index, (15, 16))
        self.assertGreater(event.silhouette.size, 0)

    def test_wrist_near_node_without_detected_hand_does_not_capture(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        current = renderer_pose(0.02)
        node_x, node_y = renderer._particles._touch_node_position(320, 240)
        current[15].x, current[15].y = node_x / 320.0, node_y / 240.0
        for _ in range(6):
            renderer.render(frame, current, None, motion, 30.0)
        self.assertEqual(len(renderer._particles._motion_score_samples), 0)
        self.assertTrue(all(
            contact.node_index is None
            for contact in renderer._particles._rail_contacts.values()
        ))
        self.assertEqual(sounds, [])

    def test_either_hand_can_touch_the_node(self):
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        for wrist_index in (15, 16):
            with self.subTest(wrist_index=wrist_index):
                sounds = []
                renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
                visual = renderer._particles
                x, y = visual._touch_node_position(320, 240)
                x, y = x / 320.0, y / 240.0
                hand = TrackedHand(
                    wrist_index,
                    ((0.5, 0.1), (x - .01, y - .01),
                     (x + .01, y - .01), (x, y + .01)),
                )
                for _ in range(3):
                    renderer.render(frame, renderer_pose(.02), None, motion, 30.0, hands=(hand,))
                self.assertEqual(len(visual._node_touch_events), 1)
                self.assertEqual(visual._node_touch_events[0].wrist_index, wrist_index)
                self.assertEqual(sounds, [(0, "left", 0.0)])

    def test_touch_reports_peak_wrist_speed_during_contact(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        node_x, node_y = renderer._particles._touch_node_position(320, 240)
        x, y = node_x / 320.0, node_y / 240.0
        hand = TrackedHand(15, ((x, y), (x - .01, y - .01),
                                (x + .01, y - .01), (x, y + .01)))
        for wrist_x in (0.25, 0.35, 0.35):
            current = renderer_pose(.02)
            current[15].x = wrist_x
            renderer.render(frame, current, None, motion, 30.0, hands=(hand,))

        self.assertEqual(len(sounds), 1)
        self.assertEqual(sounds[0][:2], (0, "left"))
        self.assertGreater(sounds[0][2], renderer._particles._hand_speed[15])

    def test_both_hands_can_play_together_with_one_body_memory(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        visual = renderer._particles
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        node = visual._touch_node_position(320, 240)

        def hand(wrist):
            x, y = node[0] / 320.0, node[1] / 240.0
            return TrackedHand(wrist, ((x, y), (x - .01, y - .01),
                                       (x + .01, y - .01), (x, y + .01)))

        hands = (hand(15), hand(16))
        for index in range(25):
            renderer.render(
                frame, renderer_pose(.02), None, motion, 30.0,
                hands=hands if index % 2 == 0 else hands[::-1],
            )

        self.assertEqual([(node, side) for node, side, _ in sounds],
                         [(0, "left"), (0, "left")])
        self.assertEqual(len(visual._memory_anchors), 1)
        self.assertEqual(len(visual._node_touch_events), 2)
        self.assertNotEqual(visual._touch_node_position(320, 240), node)
        self.assertEqual(visual._node_sequence, 1)

    def test_relocated_node_requires_hand_to_leave_before_another_touch(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        visual = renderer._particles
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        original = visual._touch_node_position(320, 240)

        def hand(position):
            x, y = position[0] / 320.0, position[1] / 240.0
            return TrackedHand(15, ((x, y), (x - .01, y - .01),
                                    (x + .01, y - .01), (x, y + .01)))

        for _ in range(30):
            renderer.render(frame, renderer_pose(.02), None, motion, 30.0,
                            hands=(hand(original),))
        moved = visual._touch_node_position(320, 240)
        self.assertNotEqual(moved, original)
        self.assertEqual(len(sounds), 1)

        for _ in range(3):
            renderer.render(frame, renderer_pose(.02), None, motion, 30.0,
                            hands=(hand(moved),))
        self.assertEqual([(node, side) for node, side, _ in sounds],
                         [(0, "left"), (0, "right")])
        self.assertNotEqual(visual._touch_node_position(320, 240), moved)
        renderer.reset()
        self.assertEqual(visual._touch_node_position(320, 240), original)
        self.assertEqual(visual._node_sequence, 0)

    def test_node_does_not_move_if_body_cannot_be_recorded(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        visual = renderer._particles
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        position = visual._touch_node_position(320, 240)
        x, y = position[0] / 320.0, position[1] / 240.0
        hand = TrackedHand(15, ((x, y), (x - .01, y - .01),
                                (x + .01, y - .01), (x, y + .01)))
        points = renderer_pose(.02)
        points[23].visibility = points[24].visibility = 0.0
        for _ in range(5):
            renderer.render(frame, points, None, motion, 30.0, hands=(hand,))

        self.assertEqual(visual._touch_node_position(320, 240), position)
        self.assertEqual(visual._node_sequence, 0)
        self.assertEqual(sounds, [])

    def test_second_hand_can_play_while_first_is_held_and_cooling_down(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        visual = renderer._particles
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        def hand(wrist, position):
            x, y = position[0] / 320.0, position[1] / 240.0
            return TrackedHand(wrist, ((x, y), (x - .01, y - .01),
                                       (x + .01, y - .01), (x, y + .01)))

        left = hand(15, visual._touch_node_position(320, 240))
        for _ in range(4):
            renderer.render(frame, renderer_pose(.02), None, motion, 30.0, hands=(left,))
        right = hand(16, visual._touch_node_position(320, 240))
        for _ in range(3):
            renderer.render(frame, renderer_pose(.02), None, motion, 30.0, hands=(left, right))

        self.assertEqual([(node, side) for node, side, _ in sounds],
                         [(0, "left"), (0, "right")])
        self.assertEqual(len(visual._memory_anchors), 2)

    def test_old_node_cannot_be_touched_after_next_node_appears(self):
        sounds = []
        renderer = StageRenderer(on_node_touch=lambda *touch: sounds.append(touch))
        visual = renderer._particles
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        node = visual._touch_node_position(320, 240)

        def hand(wrist):
            x, y = node[0] / 320.0, node[1] / 240.0
            return TrackedHand(wrist, ((x, y), (x - .01, y - .01),
                                       (x + .01, y - .01), (x, y + .01)))

        left, right = hand(15), hand(16)
        for hands in ((left,),) + ((left, right),) * 4:
            renderer.render(frame, renderer_pose(.02), None, motion, 30.0, hands=hands)

        self.assertEqual([(node, side) for node, side, _ in sounds],
                         [(0, "left")])
        self.assertEqual(len(visual._memory_anchors), 1)
        self.assertEqual(visual._node_sequence, 1)

    def test_leaving_node_resets_contact_dwell(self):
        renderer = StageRenderer()
        visual = renderer._particles
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        motion = MotionState(energy=0.2, is_still=False)
        node = visual._touch_node_position(320, 240)
        for position in (node, node, (310, 10), node, node):
            x, y = position[0] / 320.0, position[1] / 240.0
            hand = TrackedHand(15, ((x, y), (x - .01, y - .01),
                                    (x + .01, y - .01), (x, y + .01)))
            renderer.render(frame, renderer_pose(.02), None, motion, 30.0, hands=(hand,))
        self.assertEqual(len(visual._motion_score_samples), 0)

    def test_reset_clears_archive_state(self):
        renderer = StageRenderer()
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        renderer.render(
            frame,
            renderer_pose(),
            None,
            MotionState(energy=0.3, is_still=False),
            30.0,
        )
        renderer.reset()
        self.assertIsNone(renderer.state)

    def test_room_trace_and_spatial_memories_are_rendered(self):
        renderer = StageRenderer()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        moving = MotionState(
            energy=0.3,
            is_still=False,
            action="TRAVELLING",
            action_confidence=0.9,
            travel_speed=0.2,
        )

        for index in range(45):
            current = renderer_pose(0.15)
            shift = index * 0.009
            for point in current:
                point.x += shift
            if index in range(0, 3) or index in range(15, 18) or index in range(30, 33):
                gesture = "OPEN_PALM"
            elif index in range(3, 6) or index in range(18, 21) or index in range(33, 36):
                gesture = "CLOSED_FIST"
            else:
                gesture = "NO_HAND"
            output = renderer.render(
                frame, current, None, moving, 30.0, gesture=gesture
            )

        self.assertGreater(len(renderer._particles._room_trace), 5)
        self.assertGreater(len(renderer._particles._memory_anchors), 2)
        self.assertGreater(int(output.max()), 0)

    def test_returning_to_an_old_position_changes_memory_state(self):
        renderer = StageRenderer()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        moving = MotionState(
            energy=0.3,
            is_still=False,
            action="TRAVELLING",
            travel_speed=0.2,
        )

        for index in range(55):
            current = renderer_pose(0.15)
            shift = index * 0.009
            for point in current:
                point.x += shift
            if index in range(0, 3) or index in range(20, 23) or index in range(40, 43):
                gesture = "OPEN_PALM"
            elif index in range(3, 6) or index in range(23, 26) or index in range(43, 46):
                gesture = "CLOSED_FIST"
            else:
                gesture = "NO_HAND"
            renderer.render(frame, current, None, moving, 30.0, gesture=gesture)

        for _ in range(20):
            renderer.render(frame, current, None, moving, 30.0, gesture="NO_HAND")

        observed = set()
        for index in range(20):
            current = renderer_pose(0.15)
            shift = 0.49 - index * 0.018
            for point in current:
                point.x += shift
            renderer.render(frame, current, None, moving, 30.0, gesture="NO_HAND")
            observed.add(renderer._particles._memory_state)

        self.assertTrue(
            {
                "RETURN TO THE HELD BODY",
                "MATCH THE HELD BODY",
                "HOLD THE MATCH",
            }.intersection(observed)
        )

    def test_a_fist_captures_once_until_the_palm_reopens(self):
        renderer = StageRenderer()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        body = renderer_pose(0.15)
        motion = MotionState(energy=0.1, action="STILL")

        for _ in range(3):
            renderer.render(frame, body, None, motion, 30.0, gesture="OPEN_PALM")
        for _ in range(12):
            renderer.render(frame, body, None, motion, 30.0, gesture="CLOSED_FIST")

        self.assertEqual(len(renderer._particles._memory_anchors), 1)

        for _ in range(3):
            renderer.render(frame, body, None, motion, 30.0, gesture="OPEN_PALM")
        for _ in range(3):
            renderer.render(frame, body, None, motion, 30.0, gesture="CLOSED_FIST")

        self.assertEqual(len(renderer._particles._memory_anchors), 2)
        self.assertEqual(renderer._particles._capture_count, 2)

    def test_status_bar_turns_red_when_one_fist_is_detected(self):
        renderer = StageRenderer()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        output = renderer.render(
            frame,
            renderer_pose(0.15),
            None,
            MotionState(energy=0.1, action="STILL"),
            30.0,
            gesture="CLOSED_FIST",
        )

        blue, green, red = output[41, 10]
        self.assertGreater(int(red), 200)
        self.assertLess(int(blue), 80)

    def test_held_body_persists_until_a_returned_pose_matches(self):
        renderer = StageRenderer()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        motion = MotionState(energy=0.2, action="TRAVELLING")

        marked = renderer_pose(0.15)
        for point in marked:
            point.x -= 0.25
        for _ in range(3):
            renderer.render(frame, marked, None, motion, 30.0, gesture="OPEN_PALM")
        for _ in range(3):
            renderer.render(frame, marked, None, motion, 30.0, gesture="CLOSED_FIST")

        far = renderer_pose(0.15)
        for point in far:
            point.x += 0.25
        for _ in range(35):
            renderer.render(frame, far, None, motion, 30.0, gesture="NO_HAND")
        self.assertEqual(len(renderer._particles._memory_anchors), 1)
        memory = renderer._particles._memory_anchors[0]
        self.assertTrue(memory.has_been_left)
        self.assertEqual(memory.dissolve, 0.0)

        returned = renderer_pose(0.15)
        for point in returned:
            point.x -= 0.25
        for _ in range(26):
            renderer.render(frame, returned, None, motion, 30.0, gesture="NO_HAND")

        self.assertGreater(renderer._particles._memory_anchors[0].dissolve, 0.0)
        self.assertEqual(renderer._particles._memory_state, "MEMORY RELEASING")

        particle_layer = np.zeros_like(frame)
        renderer._particles._draw_dissolve_particles(particle_layer, 640, 360)
        outside_body = renderer._particles._current_body_mask < 68
        self.assertGreater(np.count_nonzero(particle_layer[outside_body]), 0)

        for _ in range(45):
            renderer.render(frame, returned, None, motion, 30.0, gesture="NO_HAND")
        self.assertEqual(len(renderer._particles._memory_anchors), 0)

    def test_body_window_reveals_more_camera_content_when_closer(self):
        frame = np.full((360, 640, 3), 180, dtype=np.uint8)
        motion = MotionState(energy=0.2, action="MOVING")

        def scaled_pose(scale):
            body = renderer_pose(0.15)
            for point in body:
                point.x = 0.5 + (point.x - 0.5) * scale
                point.y = 0.5 + (point.y - 0.5) * scale
            return body

        far_renderer = StageRenderer()
        far_mask = np.zeros((360, 640), dtype=np.float32)
        far_mask[110:250, 265:375] = 1.0
        far = far_renderer.render(
            frame, scaled_pose(0.55), far_mask, motion, 30.0
        )

        near_renderer = StageRenderer()
        near_mask = np.zeros((360, 640), dtype=np.float32)
        near_mask[35:335, 175:465] = 1.0
        near = near_renderer.render(
            frame, scaled_pose(1.15), near_mask, motion, 30.0
        )

        self.assertIsNotNone(far_renderer._particles._body_window)
        self.assertIsNotNone(near_renderer._particles._body_window)
        far_left, far_top, far_right, far_bottom = far_renderer._particles._body_window
        near_left, near_top, near_right, near_bottom = near_renderer._particles._body_window
        far_area = (far_right - far_left) * (far_bottom - far_top)
        near_area = (near_right - near_left) * (near_bottom - near_top)
        self.assertGreater(near_area, far_area)
        self.assertGreater(np.count_nonzero(near), np.count_nonzero(far))
        self.assertTrue(np.array_equal(near[-1, 0], np.zeros(3, dtype=np.uint8)))


def tracker_pose(x: float):
    return [
        SimpleNamespace(x=x, y=0.5, z=0.0, visibility=1.0)
        for _ in range(33)
    ]


class PoseContinuityFilterTests(unittest.TestCase):
    def test_bridges_a_short_detection_gap(self):
        continuity = PoseContinuityFilter(max_gap_frames=3)
        continuity.update(tracker_pose(0.4), np.ones((4, 4), dtype=np.float32))

        held = continuity.update(None, None)

        self.assertTrue(held.detected)
        self.assertTrue(held.predicted)
        self.assertEqual(held.missing_frames, 1)
        self.assertGreater(float(np.max(held.mask)), 0.0)

    def test_stops_predicting_after_the_grace_window(self):
        continuity = PoseContinuityFilter(max_gap_frames=2)
        continuity.update(tracker_pose(0.4), None)

        self.assertTrue(continuity.update(None, None).detected)
        self.assertTrue(continuity.update(None, None).detected)
        self.assertFalse(continuity.update(None, None).detected)

    def test_smooths_jitter_without_freezing_fast_travel(self):
        continuity = PoseContinuityFilter(max_gap_frames=2)
        continuity.update(tracker_pose(0.4), None)

        small_move = continuity.update(tracker_pose(0.42), None)
        fast_move = continuity.update(tracker_pose(0.8), None)

        self.assertGreater(small_move.landmarks[0].x, 0.4)
        self.assertLess(small_move.landmarks[0].x, 0.42)
        self.assertGreater(fast_move.landmarks[0].x, 0.68)


class HandGestureTrackerTests(unittest.TestCase):
    def test_hand_landmarks_are_returned_even_without_a_recognized_gesture(self):
        tracker = HandGestureTracker.__new__(HandGestureTracker)
        tracker._frame = 0
        tracker._stride = 1
        tracker._last_timestamp_ms = -1
        landmarks = [SimpleNamespace(x=0.1 + i * 0.01, y=0.4) for i in range(21)]
        result = SimpleNamespace(
            gestures=[[]],
            hand_landmarks=[landmarks],
            handedness=[[SimpleNamespace(category_name="Left")]],
        )
        tracker._recognizer = SimpleNamespace(recognize_for_video=lambda image, timestamp: result)

        tracked = tracker.process(np.zeros((10, 10, 3), dtype=np.uint8), 0)

        self.assertEqual(tracked.name, "NO_HAND")
        self.assertEqual(tracked.hand_count, 1)
        self.assertEqual(tracked.hands[0].wrist_index, 15)
        self.assertEqual(tracked.hands[0].landmarks[8], (0.18, 0.4))

    def test_a_single_closed_fist_is_a_capture_command(self):
        gestures = [[SimpleNamespace(category_name="Closed_Fist", score=0.88)]]

        result = HandGestureTracker.choose_gesture(gestures)

        self.assertEqual(result.name, "CLOSED_FIST")
        self.assertEqual(result.hand_count, 1)

    def test_closed_fist_has_priority_over_an_open_second_hand(self):
        gestures = [
            [SimpleNamespace(category_name="Open_Palm", score=0.92)],
            [SimpleNamespace(category_name="Closed_Fist", score=0.81)],
        ]

        result = HandGestureTracker.choose_gesture(gestures)

        self.assertEqual(result.name, "CLOSED_FIST")
        self.assertEqual(result.hand_count, 2)

    def test_low_confidence_gesture_is_ignored(self):
        gestures = [[SimpleNamespace(category_name="Closed_Fist", score=0.2)]]

        result = HandGestureTracker.choose_gesture(gestures)

        self.assertEqual(result.name, "NO_HAND")


if __name__ == "__main__":
    unittest.main()
