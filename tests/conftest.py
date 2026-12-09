"""Shared fixtures: synthetic tracks whose correct loop points are known in advance.

The test track is an intro followed by the same 8-note pattern repeated several times,
so any loop whose length is a whole number of patterns is seamless.
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

SR = 22050
BEAT_SAMPLES = SR // 2  # 120 bpm
INTRO_NOTES = [50, 53, 57, 59]
PATTERN_NOTES = [60, 64, 67, 72, 69, 65, 62, 67]
PATTERN_REPEATS = 4

INTRO_SAMPLES = len(INTRO_NOTES) * BEAT_SAMPLES
PATTERN_SAMPLES = len(PATTERN_NOTES) * BEAT_SAMPLES

# Loop points are located on ~23ms STFT frames, then nudged to a zero crossing (+/-5ms)
SAMPLE_TOLERANCE = int(0.03 * SR)


def _note(midi: int) -> np.ndarray:
    t = np.arange(BEAT_SAMPLES) / SR
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    tone = sum(np.sin(2 * np.pi * freq * h * t) / h for h in range(1, 5))
    attack = np.minimum(1.0, t / 0.005)
    return tone * attack * np.exp(-4 * t)


def make_track() -> np.ndarray:
    notes = INTRO_NOTES + PATTERN_NOTES * PATTERN_REPEATS + PATTERN_NOTES[:1]
    y = np.concatenate([_note(n) for n in notes])
    return (0.5 * y / np.max(np.abs(y))).astype(np.float32)


@pytest.fixture(scope="session")
def track() -> np.ndarray:
    return make_track()


@pytest.fixture(scope="session")
def audio_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("audio")


@pytest.fixture(scope="session")
def track_path(audio_dir, track):
    path = audio_dir / "track.wav"
    sf.write(path, track, SR, subtype="FLOAT")
    return str(path)


@pytest.fixture(scope="session")
def stereo_track_path(audio_dir, track):
    path = audio_dir / "stereo.wav"
    sf.write(path, np.stack([track, 0.8 * track], axis=1), SR, subtype="FLOAT")
    return str(path)


@pytest.fixture(scope="session")
def silent_path(audio_dir):
    path = audio_dir / "silent.wav"
    sf.write(path, np.zeros(SR, dtype=np.float32), SR)
    return str(path)


@pytest.fixture
def flac_track_path(tmp_path, track):
    """A fresh FLAC copy per test, since tagging tests write next to it."""
    path = tmp_path / "track.flac"
    sf.write(path, track, SR, format="FLAC")
    return str(path)


def assert_whole_patterns(loop_start: int, loop_end: int):
    """Asserts that a loop spans a whole number of repeated patterns."""
    length = loop_end - loop_start
    n_patterns = round(length / PATTERN_SAMPLES)
    assert n_patterns >= 1, f"loop of {length} samples is shorter than one pattern"
    assert abs(length - n_patterns * PATTERN_SAMPLES) <= SAMPLE_TOLERANCE, (
        f"loop of {length} samples is not a multiple of the {PATTERN_SAMPLES}-sample pattern"
    )


# Tests from upstream

def make_loopable_wav(
    filepath: str | Path,
    sr: int = 22050,
    duration_s: float = 8.0,
) -> Path:
    """Generates a deterministic stereo WAV with a repeating musical pattern."""
    path = Path(filepath)
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    phase = t % 2.0
    freq = np.where(
        phase < 0.5,
        220.0,
        np.where(phase < 1.0, 277.18, np.where(phase < 1.5, 329.63, 440.0)),
    )
    env = 0.5 + 0.3 * np.sin(2 * np.pi * 2.0 * t)
    sig = (0.4 * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    stereo = np.column_stack([sig, sig * 0.9])
    sf.write(str(path), stereo, sr, format="WAV")
    return path


@pytest.fixture
def loopable_wav(tmp_path: Path) -> Path:
    """An 8-second stereo loopable WAV file at 22.05 kHz."""
    return make_loopable_wav(tmp_path / "track.wav", sr=22050, duration_s=8.0)


@pytest.fixture
def short_wav(tmp_path: Path) -> Path:
    """A 4-second stereo WAV file at 22.05 kHz."""
    return make_loopable_wav(tmp_path / "track.wav", sr=22050, duration_s=4.0)


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner()
