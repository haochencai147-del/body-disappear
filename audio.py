from __future__ import annotations

import math
from queue import Empty, SimpleQueue
import sys
from typing import Literal

import numpy as np
import sounddevice as sd


class TouchSounds:
    """Play overlapping electronic phrases for successfully recorded contacts."""

    def __init__(self) -> None:
        self._sample_rate = 44100
        self._pending: SimpleQueue[tuple[np.ndarray, np.ndarray]] = SimpleQueue()
        self._voices: list[tuple[np.ndarray, int]] = []
        frequencies = (523.25, 493.88, 440.0, 392.0, 329.63, 293.66, 261.63)
        self._phrases = {
            side: tuple(
                (self._make_phrase(frequency, side, 0.0),
                 self._make_phrase(frequency, side, 1.0))
                for frequency in frequencies
            )
            for side in ("left", "right")
        }
        self._tails = tuple(self._make_tail(frequency) for frequency in frequencies)
        self._stream: sd.OutputStream | None = None

    def _make_tail(self, frequency: float) -> np.ndarray:
        time = np.arange(int(self._sample_rate * 5.5), dtype=np.float32) / self._sample_rate
        fade = np.clip((5.5 - time) / 3.5, 0.0, 1.0)
        envelope = (1.0 - np.exp(-time * 9.0)) * fade * fade * (3.0 - 2.0 * fade)
        phase = 2.0 * np.pi * (frequency / 2.0) * time
        return np.asarray(
            0.035 * envelope * (
                np.sin(phase)
                + 0.28 * np.sin(phase * 1.003)
                + 0.18 * np.sin(phase * 2.0)
            ),
            dtype=np.float32,
        )

    def _make_phrase(self, frequency: float, side: str, intensity: float) -> np.ndarray:
        phrase = np.zeros(int(self._sample_rate * 1.7), dtype=np.float32)
        if side == "left":
            time = np.arange(int(self._sample_rate * 0.32), dtype=np.float32) / self._sample_rate
            envelope = (1.0 - np.exp(-time * 100.0)) * np.exp(-time * 12.0)
            envelope[-int(self._sample_rate * 0.02):] *= np.linspace(
                1.0, 0.0, int(self._sample_rate * 0.02)
            )
            phase = 2.0 * np.pi * (
                frequency / 4.0 * time
                + (0.25 + 0.5 * intensity) * (1.0 - np.exp(-time * 25.0))
            )
            tone = envelope * (
                np.sin(phase) + intensity * 0.5 * np.sin(phase * 2.0) * np.exp(-time * 5.0)
            )
            for start_time, gain in ((0.0, 0.22), (0.25, 0.13), (0.75, 0.16)):
                start = int(start_time * self._sample_rate)
                phrase[start:start + len(tone)] += gain * (0.75 + 0.25 * intensity) * tone
            return phrase

        time = np.arange(int(self._sample_rate * 0.8), dtype=np.float32) / self._sample_rate
        attack = 35.0 + intensity * 105.0
        envelope = (1.0 - np.exp(-time * attack)) * np.exp(-time * 6.0)
        envelope[-int(self._sample_rate * 0.02):] *= np.linspace(
            1.0, 0.0, int(self._sample_rate * 0.02)
        )

        # A 120 BPM eighth-note arpeggio starts immediately with each touch.
        for step, (interval, gain) in enumerate(((0, 0.18), (7, 0.10), (12, 0.08), (7, 0.06))):
            pitch = frequency * 2.0 ** (interval / 12.0)
            phase = 2.0 * np.pi * pitch * time
            tone = envelope * (
                np.sin(phase)
                + (0.12 + intensity * 0.65) * np.sin(phase * 2.0) * np.exp(-time * 4.0)
                + intensity * 0.35 * np.sin(phase * 3.0) * np.exp(-time * 8.0)
            )
            start = int(step * 0.25 * self._sample_rate)
            phrase[start:start + len(tone)] += gain * (0.75 + 0.25 * intensity) * tone
        return phrase

    def play(self, node_index: int, side: Literal["left", "right"], speed: float) -> None:
        if side not in self._phrases:
            raise ValueError(f"Unknown touch side: {side}")
        if not 0 <= node_index < len(self._phrases[side]):
            raise ValueError(f"Unknown touch node: {node_index}")
        if not math.isfinite(speed) or speed < 0:
            raise ValueError(f"Invalid wrist speed: {speed}")
        intensity = min(speed / 1.5, 1.0)
        soft, bright = self._phrases[side][node_index]
        self._pending.put((
            soft * (1.0 - intensity) + bright * intensity,
            self._tails[node_index],
        ))

    def _render_audio(self, outdata: np.ndarray, frames: int, _time, status) -> None:
        if status:
            print(f"Audio output warning: {status}", file=sys.stderr)
        while True:
            try:
                phrase, tail = self._pending.get_nowait()
            except Empty:
                break
            self._voices.append((phrase, 0))
            self._voices.append((tail, 0))

        mixed = np.zeros(frames, dtype=np.float32)
        active = []
        for note, position in self._voices:
            count = min(frames, len(note) - position)
            mixed[:count] += note[position : position + count]
            position += count
            if position < len(note):
                active.append((note, position))
        self._voices = active
        outdata[:, 0] = np.tanh(mixed)

    def __enter__(self) -> TouchSounds:
        try:
            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                callback=self._render_audio,
            )
            self._stream.start()
        except sd.PortAudioError as error:
            if self._stream is not None:
                self._stream.close()
            raise RuntimeError(f"Could not open audio output: {error}") from error
        return self

    def __exit__(self, *_args) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
