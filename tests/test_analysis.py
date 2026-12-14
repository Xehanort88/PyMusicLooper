import librosa
import numpy as np
import pytest
import soundfile as sf
from conftest import (
    INTRO_SAMPLES,
    PATTERN_SAMPLES,
    SAMPLE_TOLERANCE,
    SR,
    assert_whole_patterns,
)
from numba import njit

from pymusiclooper import analysis
from pymusiclooper.analysis import (
    LoopPair,
    _analyze_audio,
    _boundary_loudness_csum,
    _boundary_loudness_diff_db,
    _calculate_loop_score,
    _calculate_subseq_beat_similarity,
    _crackle_penalty,
    _deduplicate_loop_pairs,
    _frame_power,
    _loudness_jump_penalty,
    _macro_loudness_cliff_db,
    _macro_loudness_cliff_penalty,
    _prioritize_duration,
    _transition_crackle_excess,
    _weights,
    find_best_loop_points,
    nearest_zero_crossing,
    refine_loop_transition,
)
from pymusiclooper.audio import MLAudio
from pymusiclooper.core import MusicLooper
from pymusiclooper.exceptions import LoopNotFoundError


@pytest.fixture(scope="module")
def looper(track_path):
    return MusicLooper(track_path)


@pytest.fixture(scope="module")
def pairs(looper):
    return looper.find_loop_pairs()


# --- End-to-end loop detection ---


def test_best_loop_spans_whole_patterns(pairs):
    best = pairs[0]
    assert_whole_patterns(best.loop_start, best.loop_end)
    assert best.loop_start >= INTRO_SAMPLES - SAMPLE_TOLERANCE, "loop should not start inside the intro"


def test_best_loop_scores_highly(pairs):
    assert pairs[0].score > 0.95


def test_pairs_are_sorted_ordered_and_in_bounds(looper, pairs):
    scores = [pair.score for pair in pairs[1:]]
    assert scores == sorted(scores, reverse=True)
    for pair in pairs:
        assert 0 <= pair.loop_start < pair.loop_end <= looper.mlaudio.length


def test_default_min_duration_is_35_percent_of_track(looper, pairs):
    min_samples = 0.35 * looper.mlaudio.length
    assert all(p.loop_end - p.loop_start >= min_samples - SAMPLE_TOLERANCE - SR for p in pairs)


def test_min_and_max_loop_duration_respected(looper):
    pairs = looper.find_loop_pairs(min_loop_duration=5, max_loop_duration=9)
    for pair in pairs:
        seconds = (pair.loop_end - pair.loop_start) / SR
        assert 5 - 0.05 <= seconds <= 9 + 0.05
    assert_whole_patterns(pairs[0].loop_start, pairs[0].loop_end)


def test_approx_loop_position_respected(looper):
    pairs = looper.find_loop_pairs(approx_loop_start=6.0, approx_loop_end=14.0)
    best = pairs[0]
    assert abs(best.loop_start / SR - 6.0) <= 2.05
    assert abs(best.loop_end / SR - 14.0) <= 2.05
    assert_whole_patterns(best.loop_start, best.loop_end)


@pytest.mark.parametrize(
    ("approx", "message"),
    [
        ((14.0, 6.0), "must come before the approximate loop end"),
        ((6.0, 30.0), "is past the end of"),
    ],
)
def test_approx_loop_position_rejects_impossible_positions(looper, approx, message):
    with pytest.raises(LoopNotFoundError, match=message):
        looper.find_loop_pairs(approx_loop_start=approx[0], approx_loop_end=approx[1])


def test_approx_loop_position_error_explains_the_search(looper, monkeypatch):
    monkeypatch.setattr(analysis, "_find_candidate_pairs", lambda *args: [])
    with pytest.raises(LoopNotFoundError) as excinfo:
        looper.find_loop_pairs(approx_loop_start=6.0, approx_loop_end=14.0)
    message = str(excinfo.value)
    assert "within 2s of 6.000s" in message
    assert "within 2s of 14.000s" in message
    assert "4.000s to 12.000s long" in message


def test_disable_pruning_keeps_at_least_as_many_pairs(looper, pairs):
    unpruned = looper.find_loop_pairs(disable_pruning=True)
    assert len(unpruned) >= len(pairs)


def test_impossible_constraints_raise(looper):
    with pytest.raises(LoopNotFoundError):
        looper.find_loop_pairs(min_loop_duration=60)


def test_prioritize_duration_sees_real_loop_positions(monkeypatch, looper):
    durations_seen = []
    original = analysis._prioritize_duration

    def spy(pair_list):
        durations_seen.extend(p.loop_end - p.loop_start for p in pair_list)
        return original(pair_list)

    monkeypatch.setattr(analysis, "_prioritize_duration", spy)
    looper.find_loop_pairs()

    assert durations_seen, "_prioritize_duration was not called"
    assert max(durations_seen) > 0


# --- Scoring ---


def _pair(start, end, score, loudness=0.1):
    return LoopPair(0, 0, note_distance=0.0, loudness_difference=loudness, score=score, loop_start=start, loop_end=end)


def test_prioritize_duration_prefers_longest_among_tied_scores():
    pairs = [_pair(0, 100, 1.0), _pair(0, 300, 1.0), _pair(0, 900, 0.5)]
    _prioritize_duration(pairs)
    assert pairs[0].loop_end == 300


def test_prioritize_duration_keeps_clearly_better_score_first():
    pairs = [_pair(0, 100, 0.99), _pair(0, 300, 0.90)]
    _prioritize_duration(pairs)
    assert pairs[0].loop_end == 100


def _random_chroma(n_frames=200, seed=0):
    return np.random.default_rng(seed).random((12, n_frames))


def test_identical_sequences_score_one():
    chroma = _random_chroma()
    # Identical before and after both loop points (the score blends in the weaker direction)
    chroma[:, 90:150] = chroma[:, 10:70]
    score = _calculate_loop_score(30, 110, chroma, test_duration=20, weights=_weights(20, start=5))
    assert score == pytest.approx(1.0)


def test_unrelated_sequences_score_lower():
    chroma = _random_chroma()
    # Identical before and after both loop points (the score blends in the weaker direction)
    chroma[:, 90:150] = chroma[:, 10:70]
    matching = _calculate_loop_score(30, 110, chroma, test_duration=20, weights=_weights(20, start=5))
    unrelated = _calculate_loop_score(30, 160, chroma, test_duration=20, weights=_weights(20, start=5))
    assert unrelated < matching


def test_truncated_lookbehind_weights_frames_nearest_the_loop_point():
    chroma = _random_chroma()
    # Only 3 frames exist before b1=3; they match the 3 frames before b2=100
    chroma[:, 0:3] = chroma[:, 97:100]
    weights = _weights(20, start=10)[::-1]  # heaviest weight on the frame right before the loop point

    score = _calculate_subseq_beat_similarity(3, 100, chroma, -20, weights=weights)

    # Fewer frames than a quarter of the tested length: padded with non-matching frames up to that quarter
    assert score == pytest.approx(weights[-3:].sum() / weights[-5:].sum())


# --- Memory/speed optimized features: must give the same results as the straightforward computations ---


@njit
def _reference_norm(a):
    return np.sqrt(np.sum(np.abs(a) ** 2, axis=0))


@njit
def _reference_candidate_pairs(chroma, power_db, beats, min_loop_duration, max_loop_duration):
    """The original array-based candidate search, on the full chroma and dB spectrograms."""
    candidate_pairs = []
    deviation = _reference_norm(chroma[..., beats] * 0.0875)
    for idx, loop_end in enumerate(beats):
        for loop_start in beats:
            loop_length = loop_end - loop_start
            if loop_length < min_loop_duration:
                break
            if loop_length > max_loop_duration:
                continue
            note_distance = _reference_norm(chroma[..., loop_end] - chroma[..., loop_start])
            if note_distance <= deviation[idx]:
                loudness_difference = np.abs(np.max(power_db[..., loop_end]) - np.max(power_db[..., loop_start]))
                if loudness_difference <= 3.5:
                    candidate_pairs.append((int(loop_start), int(loop_end), note_distance, loudness_difference))
    return candidate_pairs


def test_candidate_pairs_match_array_based_search():
    rng = np.random.default_rng(3)
    n_frames = 3000
    # A repeating pattern with a little noise, so that many (but not all) beat pairs are candidates
    chroma = (np.tile(rng.random((12, 100)), 30) + 0.05 * rng.random((12, n_frames))).astype(np.float32)
    # Loudness differences spread around the 3.5 dB threshold
    power_db = (np.tile(rng.random((40, 100)) * 8, 30) + 2 * rng.random((40, n_frames))).astype(np.float32)
    beats = np.sort(rng.choice(n_frames, size=600, replace=False))

    expected = _reference_candidate_pairs(chroma, power_db, beats, 500, 2500)
    actual = analysis._find_candidate_pairs(
        np.ascontiguousarray(chroma[:, beats].T), power_db.max(axis=0)[beats], beats, 500, 2500
    )

    assert len(expected) > 100
    assert actual == expected


def test_chroma_and_loudness_match_full_spectrogram_computation(monkeypatch, looper):
    # Several chunks, including a partial one, even for the short test track
    monkeypatch.setattr(analysis, "_SPECTROGRAM_CHUNK_FRAMES", 37)

    chroma, frame_loudness, frame_power, _, _ = analysis._analyze_audio(looper.mlaudio, skip_beat_analysis=True)

    S_power = np.abs(librosa.stft(y=looper.mlaudio.audio)) ** 2
    S_weighed = librosa.perceptual_weighting(S=S_power, frequencies=librosa.fft_frequencies(sr=looper.mlaudio.rate))
    np.testing.assert_array_equal(chroma, librosa.feature.chroma_stft(S=S_power, sr=looper.mlaudio.rate))
    np.testing.assert_array_equal(frame_loudness, S_weighed.max(axis=0))
    np.testing.assert_allclose(frame_power, np.sum(10.0 ** (S_weighed.astype(np.float64) / 10.0), axis=0))


@pytest.mark.parametrize("rate", [22050, 44100, 48000])
def test_chroma_uses_the_audio_sample_rate(tmp_path, rate):
    # An A4 tone must be analyzed as the pitch class A whatever the sample rate
    # (librosa's default of 22050 Hz would shift it to G# for 48 kHz audio)
    path = tmp_path / f"a4_{rate}.wav"
    sf.write(path, 0.5 * np.sin(2 * np.pi * 440.0 * np.arange(3 * rate) / rate), rate)

    chroma, _, _, _, _ = analysis._analyze_audio(MusicLooper(str(path)).mlaudio, skip_beat_analysis=True)

    assert np.argmax(chroma.mean(axis=1)) == 9  # pitch classes start at C


# --- Sample-level alignment ---


def test_best_loops_are_sample_exact(looper, pairs):
    audio = looper.mlaudio.playback_audio
    for pair in pairs[:5]:
        assert (pair.loop_end - pair.loop_start) % PATTERN_SAMPLES == 0
        # The audio heard after jumping back is identical to what would have played
        np.testing.assert_array_equal(
            audio[pair.loop_start:pair.loop_start + 1000], audio[pair.loop_end:pair.loop_end + 1000]
        )


def _sine(freq=100.0, seconds=1.0, channels=1):
    t = np.arange(int(seconds * SR)) / SR
    y = np.sin(2 * np.pi * freq * t)
    return np.tile(y[:, np.newaxis], (1, channels))


def _assert_rising_zero_crossing(audio, idx):
    assert abs(audio[idx, 0]) < 0.05
    assert audio[idx + 1, 0] > audio[idx, 0]


@pytest.mark.parametrize("channels", [1, 2])
def test_zero_crossing_snaps_to_nearby_rising_crossing(channels):
    audio = _sine(channels=channels)
    idx = nearest_zero_crossing(audio, SR, 1000)
    assert abs(idx - 1000) <= SR // 200
    _assert_rising_zero_crossing(audio, idx)


def test_zero_crossing_near_start_of_audio():
    audio = _sine()
    idx = nearest_zero_crossing(audio, SR, 30)
    assert 0 <= idx <= 30 + SR // 200
    _assert_rising_zero_crossing(audio, idx)


def test_zero_crossing_keeps_index_without_a_crossing():
    audio = np.full((SR, 1), 0.8)
    assert nearest_zero_crossing(audio, SR, 1000) == 1000


# Tests from upstream

def _make_chroma(length: int, period: int, seed: int = 0) -> np.ndarray:
    """Creates a normalized 12-bin chroma spectrogram that repeats every `period` frames."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.1, 1.0, size=(12, period))
    base /= np.max(base, axis=0, keepdims=True)
    reps = (length + period - 1) // period
    return np.tile(base, (1, reps))[:, :length]


def test_clipped_lookahead_and_lookbehind_not_penalized_above_min_overlap():
    # Period 200, total length 260 -> only 60 frames of overlap (< test_length=100, >= min_frames=25)
    chroma = _make_chroma(length=260, period=200)
    test_length = 100
    weights = _weights(test_length, start=10, stop=1)

    # Near EOF: 40 frames of identical lookahead available (>= 25)
    la = _calculate_subseq_beat_similarity(20, 220, chroma, test_length, weights=weights)
    assert la == pytest.approx(1.0, abs=1e-6)

    # Near BOF: 40 frames of identical lookbehind available (>= 25)
    lb = _calculate_subseq_beat_similarity(40, 240, chroma, -test_length, weights=weights[::-1])
    assert lb == pytest.approx(1.0, abs=1e-6)


def test_lookahead_and_lookbehind_sub_min_overlap_are_symmetric_and_damped():
    # Identical chroma near boundary with only 5 frames (< min_frames=25 for test_length=100)
    chroma = _make_chroma(length=220, period=200)
    test_length = 100
    weights = _weights(test_length, start=10, stop=1)

    # 5 frames remaining after b2=215 vs 5 frames preceding b1=5
    la_tiny = _calculate_subseq_beat_similarity(15, 215, chroma, test_length, weights=weights)
    lb_tiny = _calculate_subseq_beat_similarity(5, 205, chroma, -test_length, weights=weights[::-1])

    # Mirror symmetry: lookbehind must pad zeros on the far (low-weight) side, matching lookahead
    assert lb_tiny == pytest.approx(la_tiny, abs=1e-6)
    # Guard against spurious ~1.0 scores from tiny boundary fragments
    assert 0.0 < la_tiny < 0.35


def test_zero_overlap_at_boundaries_returns_zero():
    chroma = _make_chroma(length=200, period=100)
    test_length = 80
    weights = _weights(test_length, start=10, stop=1)

    assert _calculate_subseq_beat_similarity(0, 100, chroma, -test_length, weights=weights[::-1]) == 0.0
    assert _calculate_subseq_beat_similarity(100, 200, chroma, test_length, weights=weights) == 0.0


def test_subseq_similarity_without_weights():
    chroma = _make_chroma(length=250, period=200)
    test_length = 100

    # >= min_frames (25): 40 identical frames -> 1.0
    assert _calculate_subseq_beat_similarity(10, 210, chroma, test_length, weights=None) == pytest.approx(1.0)
    assert _calculate_subseq_beat_similarity(40, 240, chroma, -test_length, weights=None) == pytest.approx(1.0)

    # < min_frames (25): 5 identical frames out of 25 -> 0.2
    assert _calculate_subseq_beat_similarity(45, 245, chroma, test_length, weights=None) == pytest.approx(0.2)
    assert _calculate_subseq_beat_similarity(5, 205, chroma, -test_length, weights=None) == pytest.approx(0.2)


def test_loop_score_prefers_exact_short_tail_over_imperfect_interior_loop():
    # True loop has period 300 with 40-frame overlap (< test_length=100, >= min_frames=25)
    # Interior candidate at period 150 has ~0.95 similarity over full 100-frame window
    rng = np.random.default_rng(7)
    base = rng.uniform(0.1, 1.0, size=(12, 300))
    base[:, 150:260] = base[:, 0:110] + rng.uniform(0.0, 0.35, size=(12, 110))
    base /= np.max(base, axis=0, keepdims=True)
    chroma = np.concatenate([base, base[:, :40]], axis=1)

    test_length = 100
    weights = _weights(test_length, start=10, stop=1)

    true_score = _calculate_loop_score(10, 310, chroma, test_length, weights=weights)
    interior_score = _calculate_loop_score(10, 160, chroma, test_length, weights=weights)

    assert true_score > 0.97
    assert true_score > interior_score


def test_prioritize_duration_promotes_longer_near_tied_candidate():
    pairs = [
        LoopPair(0, 100, note_distance=0.02, loudness_difference=0.05, score=0.99995, loop_start=0, loop_end=100_000),
        LoopPair(0, 200, note_distance=0.02, loudness_difference=0.04, score=0.99990, loop_start=0, loop_end=200_000),
    ] + [
        LoopPair(0, 120, note_distance=0.05, loudness_difference=0.20, score=0.90 - i * 0.01, loop_start=0, loop_end=120_000)
        for i in range(10)
    ]
    _prioritize_duration(pairs)
    assert pairs[0].loop_end == 200_000


def test_find_best_loop_points_short_tail_end_to_end(tmp_path):
    """End-to-end test: track with a 24s true loop and only a 2.5s repeated tail
    (shorter than the 12-beat ~6s test window) plus an imperfect 12s interior repeat."""
    sr = 22050

    def chord_bar(freqs, dur=2.0, amp=0.4):
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        beat_phase = (t % 0.5) / 0.5
        env = 0.25 + 0.75 * np.exp(-5.0 * beat_phase)
        sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
        return (amp * env * sig).astype(np.float32)

    C = [261.63, 329.63, 392.00]
    G = [196.00, 246.94, 392.00]
    Am = [220.00, 261.63, 329.63]
    F = [174.61, 220.00, 349.23]
    Dm = [293.66, 349.23, 440.00]
    Em = [329.63, 392.00, 493.88]
    Bb = [233.08, 293.66, 349.23]
    # Slightly altered chord so interior half-repeat is ~95-98% similar, not exact
    C_alt = [261.63, 329.63, 392.00, 493.88]
    G_alt = [196.00, 246.94, 392.00, 440.00]

    bars = [
        chord_bar(C), chord_bar(G), chord_bar(Am), chord_bar(F),
        chord_bar(Em), chord_bar(Dm),
        # Imperfect half-repeat at t=12s
        chord_bar(C_alt), chord_bar(G_alt), chord_bar(Am), chord_bar(F),
        chord_bar(Bb), chord_bar(Dm),
        # Exact 2.5s tail repeat starting at t=24s (shorter than 12-beat ~6s window)
        chord_bar(C, dur=2.0),
        chord_bar(G, dur=0.5),
    ]
    mono = np.concatenate(bars)
    wav_path = tmp_path / "short_tail.wav"
    sf.write(str(wav_path), np.column_stack([mono, mono]), sr)

    mlaudio = MLAudio(str(wav_path))
    pairs = find_best_loop_points(mlaudio)
    best = pairs[0]
    loop_duration_s = (best.loop_end - best.loop_start) / mlaudio.rate

    assert abs(loop_duration_s - 24.0) < 0.2
    assert best.score > 0.97


def test_analyze_audio_power_db_is_true_decibels(tmp_path):
    """Verifies `_analyze_audio` returns true A-weighted dB (no double-dB compression or sign flip)."""
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    tone = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    # First half at 0.5 amplitude, second half +2.0 dB louder, plus a quiet -30 dB section
    gain_2db = 10 ** (2.0 / 20.0)
    gain_m30db = 10 ** (-30.0 / 20.0)
    mono = np.concatenate([0.5 * tone, 0.5 * gain_2db * tone, 0.5 * gain_m30db * tone])
    wav_path = tmp_path / "db_scale.wav"
    sf.write(str(wav_path), np.column_stack([mono, mono]), sr)

    mlaudio = MLAudio(str(wav_path))
    _, frame_loudness, _, _, _ = _analyze_audio(mlaudio, skip_beat_analysis=True)

    f_ref = mlaudio.seconds_to_frames(0.5)
    f_plus2 = mlaudio.seconds_to_frames(1.5)
    f_minus30 = mlaudio.seconds_to_frames(2.5)

    assert abs(frame_loudness[f_ref] - frame_loudness[f_plus2]) == pytest.approx(2.0, abs=0.15)
    assert abs(frame_loudness[f_ref] - frame_loudness[f_minus30]) == pytest.approx(30.0, abs=0.5)


def test_loudness_jump_penalty_curve_and_cap():
    assert _loudness_jump_penalty(0.0) == 0.0
    assert _loudness_jump_penalty(-1.0) == 0.0
    # Negligible below human loudness JND (~0.5 dB)
    assert _loudness_jump_penalty(0.5) < 0.002
    # Strictly increasing and reaches full 8% cap at 3.5 dB
    assert _loudness_jump_penalty(1.5) < _loudness_jump_penalty(2.5) < _loudness_jump_penalty(3.5)
    assert _loudness_jump_penalty(3.5) == pytest.approx(0.08)
    assert _loudness_jump_penalty(10.0) == pytest.approx(0.08)


def test_boundary_loudness_diff_db_measures_step_and_handles_edges():
    # 100 frames at 10 dB, followed by 100 frames at 13 dB (+3.0 dB step at frame 100)
    power_db = np.full((4, 200), 10.0, dtype=np.float64)
    power_db[:, 100:] = 13.0
    csum = _boundary_loudness_csum(_frame_power(power_db))

    # Lookahead post-boundary comparison: [20..40) at 10 dB vs [120..140) at 13 dB -> 3.0 dB
    assert _boundary_loudness_diff_db(20, 120, csum, window_frames=20, use_lookahead=True) == pytest.approx(
        3.0, abs=1e-6
    )
    # Lookbehind pre-boundary comparison: [20..40) vs [40..60) both at 10 dB -> 0.0 dB
    assert _boundary_loudness_diff_db(40, 60, csum, window_frames=20, use_lookahead=False) == pytest.approx(
        0.0, abs=1e-6
    )
    # When post window is clipped at EOF (< window_frames // 2), falls back to pre window
    assert _boundary_loudness_diff_db(98, 198, csum, window_frames=20, use_lookahead=True) == pytest.approx(
        3.0, abs=1e-6
    )
    # When both pre and post windows are too short, falls back to fallback_db
    tiny_csum = _boundary_loudness_csum(_frame_power(np.full((4, 6), 10.0, dtype=np.float64)))
    assert _boundary_loudness_diff_db(
        2, 4, tiny_csum, window_frames=20, use_lookahead=True, fallback_db=1.25
    ) == pytest.approx(1.25)


def test_loop_score_penalizes_audible_boundary_jump():
    # Identical chroma across 300 frames, but frames 150..300 are +3.5 dB louder
    chroma = _make_chroma(length=300, period=100)
    power_db = np.full((8, 300), 10.0, dtype=np.float64)
    power_db[:, 150:] = 13.5
    csum = _boundary_loudness_csum(_frame_power(power_db))
    weights = _weights(60, start=6, stop=1)

    smooth_score = _calculate_loop_score(
        20, 120, chroma, 60, weights=weights, loudness_csum=csum, boundary_window_frames=16
    )
    jumpy_score = _calculate_loop_score(
        80, 180, chroma, 60, weights=weights, loudness_csum=csum, boundary_window_frames=16
    )

    assert smooth_score == pytest.approx(1.0, abs=1e-5)
    assert jumpy_score == pytest.approx(0.92, abs=1e-4)
    assert smooth_score > jumpy_score


def test_macro_loudness_cliff_penalty_curve_and_cap():
    assert _macro_loudness_cliff_penalty(0.0) == 0.0
    assert _macro_loudness_cliff_penalty(-1.0) == 0.0
    assert (
        _macro_loudness_cliff_penalty(1.0)
        < _macro_loudness_cliff_penalty(3.0)
        < _macro_loudness_cliff_penalty(5.0)
    )
    assert _macro_loudness_cliff_penalty(5.0) == pytest.approx(0.12)
    assert _macro_loudness_cliff_penalty(10.0) == pytest.approx(0.12)


def test_macro_loudness_cliff_db_catches_intro_cliff_without_penalizing_drops_or_fadeouts():
    # Case 1: Quiet intro [0..100) at 10 dB, loud body [100..300) at 16 dB (+6 dB step)
    # False jump from loud body (b2=220) back into quiet intro (b1=20)
    power_db = np.full((4, 300), 10.0, dtype=np.float64)
    power_db[:, 100:] = 16.0
    csum = _boundary_loudness_csum(_frame_power(power_db))
    cliff_false = _macro_loudness_cliff_db(20, 220, csum, window_frames=40)
    assert cliff_false == pytest.approx(6.0, abs=1e-5)
    assert _macro_loudness_cliff_penalty(cliff_false) == pytest.approx(0.12)

    # Case 2: Synchronized quiet -> loud drop at BOTH b1=100 and b2=220
    # Loud at [100..180) and [220..300), quiet at [60..100) and [180..220) -> d_post ~= 0 dB
    drop_db = np.full((4, 300), 10.0, dtype=np.float64)
    drop_db[:, 100:180] = 16.0
    drop_db[:, 220:300] = 16.0
    drop_csum = _boundary_loudness_csum(_frame_power(drop_db))
    assert _macro_loudness_cliff_db(100, 220, drop_csum, window_frames=40) == pytest.approx(
        0.0, abs=1e-5
    )

    # Case 3: OST fade-out: loud body [50..240), linear amplitude fade-out on [240..300)
    # True loop b1=50 -> b2=240: d_cross (e-40..e vs s..s+40) is loud -> loud (~0 dB)
    fade_db = np.full((4, 300), 10.0, dtype=np.float64)
    fade_db[:, 50:240] = 16.0
    gains = np.maximum(1.0 - np.arange(60, dtype=np.float64) / 60.0, 1e-4)
    fade_db[:, 240:300] = 16.0 + 20.0 * np.log10(gains)
    fade_csum = _boundary_loudness_csum(_frame_power(fade_db))
    assert _macro_loudness_cliff_db(50, 240, fade_csum, window_frames=40) == pytest.approx(
        0.0, abs=1e-5
    )


def test_loop_score_macro_cliff_demotes_loud_to_quiet_even_when_pre_jump_matches():
    # Identical chroma period=100 across 360 frames
    chroma = _make_chroma(length=360, period=100)
    # Quiet intro [0..120) at 10 dB, loud body [120..360) at 16 dB (+6 dB),
    # with a short 8-frame loud hit [12..20) right before b1=20 so 200 ms pre_jump_db == 0 dB.
    power_db = np.full((4, 360), 10.0, dtype=np.float64)
    power_db[:, 12:20] = 16.0
    power_db[:, 120:] = 16.0
    csum = _boundary_loudness_csum(_frame_power(power_db))
    weights = _weights(60, start=6, stop=1)

    # Without macro cliff penalty, lookbehind bypasses the 200 ms penalty (score ~= 0.9976)
    bypassed_score = _calculate_loop_score(
        20,
        220,
        chroma,
        60,
        weights=weights,
        loudness_csum=csum,
        boundary_window_frames=8,
        macro_window_frames=0,
    )
    assert bypassed_score > 0.99

    # With macro cliff penalty, loud-body -> quiet-intro candidate is decisively demoted
    demoted_score = _calculate_loop_score(
        20,
        220,
        chroma,
        60,
        weights=weights,
        loudness_csum=csum,
        boundary_window_frames=8,
        macro_window_frames=40,
    )
    true_body_score = _calculate_loop_score(
        150,
        250,
        chroma,
        60,
        weights=weights,
        loudness_csum=csum,
        boundary_window_frames=8,
        macro_window_frames=40,
    )
    assert true_body_score == pytest.approx(1.0, abs=1e-5)
    assert demoted_score < 0.89
    assert true_body_score - demoted_score > 0.11


def test_loop_score_prefers_bidirectional_over_one_sided_match():
    # Build chroma with period 100 from frame 50..250, and a unique intro on frames 0..50
    rng = np.random.default_rng(12)
    intro = rng.uniform(0.1, 1.0, size=(12, 50))
    loop = rng.uniform(0.1, 1.0, size=(12, 100))
    chroma = np.concatenate([intro, loop, loop], axis=1)
    chroma /= np.max(chroma, axis=0, keepdims=True)
    weights = _weights(40, start=4, stop=1)

    # Frame 50 vs 150: lookahead matches (1.0), lookbehind hits unique intro (low)
    one_sided = _calculate_loop_score(50, 150, chroma, 40, weights=weights)
    # Frame 90 vs 190: both lookahead and lookbehind match (1.0 / 1.0)
    two_sided = _calculate_loop_score(90, 190, chroma, 40, weights=weights)

    assert two_sided == pytest.approx(1.0, abs=1e-6)
    assert two_sided > one_sided
    # One-sided still retains > 97% so unique-intro tracks remain strongly scored
    assert one_sided > 0.97


def test_find_best_loop_points_preserves_ost_fadeout_loop(tmp_path):
    """End-to-end test: unique intro + 24s loop + 4s fade-out of loop start still picks 24s."""
    sr = 22050

    def chord_bar(freqs, dur=2.0, amp=0.4):
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        env = 0.25 + 0.75 * np.exp(-5.0 * ((t % 0.5) / 0.5))
        sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
        return (amp * env * sig).astype(np.float32)

    C = [261.63, 329.63, 392.00]
    G = [196.00, 246.94, 392.00]
    Am = [220.00, 261.63, 329.63]
    F = [174.61, 220.00, 349.23]
    Dm = [293.66, 349.23, 440.00]
    Em = [329.63, 392.00, 493.88]
    Bb = [233.08, 293.66, 349.23]
    Fs = [185.00, 233.08, 277.18]
    Eb = [311.13, 392.00, 466.16]
    C_alt = [261.63, 329.63, 392.00, 493.88]
    G_alt = [196.00, 246.94, 392.00, 440.00]

    intro = np.concatenate([chord_bar(Fs), chord_bar(Eb), chord_bar(Bb)])
    body = np.concatenate(
        [
            chord_bar(C), chord_bar(G), chord_bar(Am), chord_bar(F),
            chord_bar(Em), chord_bar(Dm),
            chord_bar(C_alt), chord_bar(G_alt), chord_bar(Am), chord_bar(F),
            chord_bar(Bb), chord_bar(Dm),
        ]
    )
    outro_raw = np.concatenate([chord_bar(C), chord_bar(G)])
    outro = outro_raw * np.linspace(1.0, 0.0, len(outro_raw), dtype=np.float32)
    mono = np.concatenate([intro, body, outro])

    wav_path = tmp_path / "ost_fadeout.wav"
    sf.write(str(wav_path), np.column_stack([mono, mono]), sr)

    mlaudio = MLAudio(str(wav_path))
    pairs = find_best_loop_points(mlaudio)
    best = pairs[0]
    loop_duration_s = (best.loop_end - best.loop_start) / mlaudio.rate

    assert abs(loop_duration_s - 24.0) < 0.2
    assert best.score > 0.98


def test_refine_loop_transition_eliminates_quadrature_stereo_crackle():
    """On quadrature stereo (L=sin, R=cos), L and R never cross zero simultaneously;
    `refine_loop_transition` must phase-align and eliminate clicks on BOTH channels."""
    sr = 44100
    n = sr * 2
    t = np.arange(n, dtype=np.float32) / sr
    # True period = 100 samples (441 Hz): L and R are 90 degrees out of phase
    left = 0.7 * np.sin(2 * np.pi * 441.0 * t)
    right = 0.7 * np.cos(2 * np.pi * 441.0 * t)
    stereo = np.column_stack([left, right])

    # Deliberately misalign loop_end by 35 samples (~0.8 ms, ~126 deg phase error)
    s0 = 10_000
    e0 = 50_035  # exact period is 40_000 samples (400 cycles)

    zc_s = nearest_zero_crossing(stereo, sr, s0)
    zc_e = nearest_zero_crossing(stereo, sr, e0)
    zc_step = float(np.max(np.abs(stereo[zc_s] - stereo[zc_e - 1])))

    rf_s, rf_e = refine_loop_transition(stereo, sr, s0, e0)
    rf_step = float(np.max(np.abs(stereo[rf_s] - stereo[rf_e - 1])))
    rf_d2 = float(
        np.max(
            np.maximum(
                np.abs(stereo[rf_s] - 2.0 * stereo[rf_e - 1] + stereo[rf_e - 2]),
                np.abs(stereo[rf_s + 1] - 2.0 * stereo[rf_s] + stereo[rf_e - 1]),
            )
        )
    )

    assert rf_e > rf_s
    # Should recover exact phase continuity across both stereo channels
    assert rf_step < 0.05
    assert rf_d2 < 0.01
    assert rf_step < zc_step


def test_refine_loop_transition_handles_tiny_audio_safely():
    tiny = np.zeros((3, 2), dtype=np.float32)
    s, e = refine_loop_transition(tiny, 44100, 0, 2)
    assert 0 <= s <= e < 3


def test_crackle_penalty_curve_and_cap():
    assert _crackle_penalty(0.0) == 0.0
    assert _crackle_penalty(-0.1) == 0.0
    assert _crackle_penalty(0.01) < 0.001
    assert _crackle_penalty(0.05) < _crackle_penalty(0.10) < _crackle_penalty(0.15)
    assert _crackle_penalty(0.15) == pytest.approx(0.05)
    assert _crackle_penalty(1.0) == pytest.approx(0.05)


def test_transition_crackle_excess_detects_step_pop_and_slope_kink():
    sr = 44100
    t = np.arange(2000, dtype=np.float64) / sr
    # Exact period = 100 samples (441 Hz)
    sine = np.sin(2 * np.pi * 441.0 * t)
    audio = np.column_stack([sine, sine])

    # 1. Exact continuous continuation: 0 excess crackle
    assert _transition_crackle_excess(audio, peak=1.0, loop_start=200, loop_end=1200) == pytest.approx(
        0.0, abs=1e-4
    )

    # 2. 0th-order amplitude step pop (quarter-cycle offset: jumping from 1.0 to 0.0)
    pop_excess = _transition_crackle_excess(audio, peak=1.0, loop_start=200, loop_end=1226)
    assert pop_excess > 0.5

    # 3. 1st-order zero-crossing slope reversal (half-cycle offset: falling zero -> rising zero)
    kink_excess = _transition_crackle_excess(audio, peak=1.0, loop_start=200, loop_end=1251)
    assert kink_excess > 0.05


def test_deduplicate_loop_pairs_exact_and_proximity():
    pairs = [
        LoopPair(0, 100, 0.01, 0.1, score=0.99, loop_start=10_000, loop_end=100_000),
        # Exact duplicate with lower score -> dropped
        LoopPair(0, 100, 0.02, 0.2, score=0.98, loop_start=10_000, loop_end=100_000),
        # Near-duplicate crossing a grid cell boundary (within 2000 samples on both) -> dropped
        LoopPair(1, 101, 0.02, 0.2, score=0.97, loop_start=11_500, loop_end=98_500),
        # Distinct loop_end (> 2000 samples apart) -> kept
        LoopPair(0, 120, 0.02, 0.2, score=0.96, loop_start=10_100, loop_end=105_000),
        # Distinct loop_start (> 2000 samples apart) -> kept
        LoopPair(20, 100, 0.02, 0.2, score=0.95, loop_start=15_000, loop_end=100_100),
    ]

    exact = _deduplicate_loop_pairs(pairs, tolerance_samples=0)
    assert len(exact) == 4
    assert exact[0].score == 0.99

    prox = _deduplicate_loop_pairs(pairs, tolerance_samples=2000)
    assert [(p.loop_start, p.loop_end) for p in prox] == [
        (10_000, 100_000),
        (10_100, 105_000),
        (15_000, 100_100),
    ]


def test_find_best_loop_points_brute_force_has_no_near_duplicates(loopable_wav):
    mlaudio = MLAudio(str(loopable_wav))
    pairs = find_best_loop_points(mlaudio, brute_force=True)
    assert len(pairs) > 0

    tol = max(1, int(round(0.05 * mlaudio.rate)))
    for i, a in enumerate(pairs):
        for b in pairs[i + 1 :]:
            assert not (
                abs(a.loop_start - b.loop_start) <= tol
                and abs(a.loop_end - b.loop_end) <= tol
            )
