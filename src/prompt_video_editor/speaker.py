"""Local, conservative visual speaker selection for two-person conversations.

This is a lip-motion heuristic with an audio-energy gate. Mixed audio alone
cannot identify who is speaking. Low confidence returns the existing group shot.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

SAMPLES_PER_SECOND = 12
MIN_HOLD_SECONDS = 2.4
CONFIRM_SECONDS = 0.65
GROUP_AFTER_SECONDS = 1.6
MIN_FACE_PIXELS = 30
PATCH_SIZE = 64


def aligned_mouth_motion(previous: np.ndarray, current: np.ndarray) -> float:
    """Estimate lower-face motion after compensating for small head shifts.

    Inputs are normalized 64x64 grayscale frontal-face patches. Return NaN
    for unreliable measurements. Scores are in grayscale intensity units.
    """
    if previous.shape != (64, 64) or current.shape != (64, 64):
        return math.nan
    a, b = previous.astype(np.float32), current.astype(np.float32)
    upper = a[8:31, 12:52]
    if upper.std() < 7 or b.std() < 9:
        return math.nan
    best = None
    # Register the upper face, ignoring the mouth. Penalize large shifts slightly.
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            shifted = b[8 + dy:31 + dy, 12 + dx:52 + dx]
            delta = shifted - upper
            light = float(np.median(delta))
            error = float(np.mean(np.abs(delta - light)))
            cost = error + 0.16 * (abs(dx) + abs(dy))
            if best is None or cost < best[0]:
                best = (cost, dx, dy, light, error)
    assert best is not None
    _, dx, dy, light, upper_error = best
    if upper_error > 13 or abs(light) > 32:
        return math.nan  # head turn, large movement or lighting change
    mouth = a[37:57, 13:51]
    other = b[37 + dy:57 + dy, 13 + dx:51 + dx]
    mouth_error = float(np.mean(np.abs(other - mouth - light)))
    return max(0.0, mouth_error - 1.45 * upper_error - 0.6)


def audio_energy_gate(
    audio: np.ndarray, times: np.ndarray, sample_rate: int = 16000
) -> np.ndarray:
    """Reject silence; audio energy is not speaker identification or true VAD."""
    if len(audio) == 0:
        return np.zeros(len(times), dtype=bool)
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float32))
    # Approximate speech-relevant frequencies with a first difference at 16kHz.
    # Removes DC/very low rumble; music and other noises can still pass the gate.
    signal = np.diff(audio, prepend=audio[0])
    radius = max(1, round(sample_rate * 0.11))
    levels = []
    for t in times:
        index = round(float(t) * sample_rate)
        section = signal[max(0, index - radius):min(len(signal), index + radius)]
        rms = np.sqrt(np.mean(section ** 2)) if len(section) else 0.0
        levels.append(20.0 * math.log10(max(float(rms), 1e-9)))
    db = np.asarray(levels)
    if not len(db):
        return np.zeros(0, dtype=bool)
    # Adapt to quieter recordings, but do not call digital silence speech.
    threshold = max(-64.0, min(-42.0, float(np.percentile(db, 80)) - 19.0))
    return db >= threshold


def read_audio(source: Path, start: float, duration: float) -> np.ndarray:
    """Decode source audio locally; absence/failure conservatively disables selection."""
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.8f}",
            "-i", str(source), "-t", f"{duration:.8f}", "-map", "0:a:0",
            "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if result.returncode != 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(result.stdout, dtype="<f4")


def select_speakers(scores: np.ndarray, audio_on: np.ndarray, sample_fps: float) -> np.ndarray:
    """Return -1 for group or a zero-based speaker index on the sampling grid.

    Require comparable, valid frontal-face measurements for both people,
    sustained dominance, and a minimum holding time between ordinary cuts.
    If the selected face disappears, return to the group promptly.
    """
    scores = np.asarray(scores, dtype=float)
    audio_on = np.asarray(audio_on, dtype=bool)
    if scores.ndim != 2 or scores.shape[0] != len(audio_on) or sample_fps <= 0:
        raise ValueError("Invalid speaker score grid.")
    n, candidates = scores.shape
    result = np.full(n, -1, dtype=int)
    if candidates != 2 or n == 0:
        return result
    window = max(3, round(0.52 * sample_fps))
    confirmation = max(2, math.ceil(CONFIRM_SECONDS * sample_fps))
    holding = max(1, math.ceil(MIN_HOLD_SECONDS * sample_fps))
    fallback = max(1, math.ceil(GROUP_AFTER_SECONDS * sample_fps))
    missing_limit = max(1, math.ceil(0.45 * sample_fps))
    current, proposed, count = -1, -2, 0
    last_switch = -holding
    uncertain = missing = 0
    for i in range(n):
        evidence = scores[max(0, i-window+1):i+1]
        gate = audio_on[max(0, i-window+1):i+1]
        comparable = np.isfinite(evidence).all(axis=1)
        valid = comparable & gate
        winner = -1
        if len(evidence) >= window and valid.sum() >= math.ceil(window * 0.65):
            average = np.mean(evidence[valid], axis=0)
            best = int(np.argmax(average))
            first, second = average[best], average[1-best]
            if first >= 2.0 and first >= 1.55 * second + 0.65:
                winner = best
        if current >= 0:
            missing = missing + 1 if not np.isfinite(scores[i, current]) else 0
        else:
            missing = 0
        uncertain = uncertain + 1 if winner < 0 else 0
        if winner >= 0 and winner != current:
            if proposed == winner:
                count += 1
            else:
                proposed, count = winner, 1
        else:
            proposed, count = -2, 0
        if current >= 0 and missing >= missing_limit:
            current, last_switch = -1, i
            proposed, count, missing = -2, 0, 0
        elif count >= confirmation and i - last_switch >= holding:
            current, last_switch = proposed, i
            proposed, count, uncertain = -2, 0, 0
        elif current >= 0 and uncertain >= fallback and i - last_switch >= holding:
            current, last_switch = -1, i
        result[i] = current
    # Avoid a new shot that lasts less than one second at the end of a scene.
    changes = np.flatnonzero(np.diff(result) != 0) + 1
    if len(changes) and n - changes[-1] < math.ceil(sample_fps):
        pos = changes[-1]
        # Never extend a missing/uncertain speaker at the end. Use the group.
        result[pos:] = -1
    return result


def face_path(rows: list[tuple[int, tuple]], positions: np.ndarray, fps: float) -> np.ndarray:
    """Interpolate only short gaps between reliable frontal-face boxes."""
    output = np.full((len(positions), 4), np.nan)
    if len(rows) < 3:
        return output
    timestamps = np.array([row[0] for row in rows])
    boxes = np.array([row[1][:4] for row in rows], dtype=float)
    right = np.searchsorted(timestamps, positions)
    left_index = np.clip(right - 1, 0, len(rows) - 1)
    right_index = np.clip(right, 0, len(rows) - 1)
    left, right_time = timestamps[left_index], timestamps[right_index]
    within = (positions >= timestamps[0]) & (positions <= timestamps[-1])
    near = np.minimum(abs(positions - left), abs(positions - right_time)) <= max(1, 0.33 * fps)
    good = within & near & ((right_time - left) <= max(1, 0.65 * fps))
    # Reduce detector-scale jitter via a short median window; preserve head motion.
    for j in range(4):
        values = boxes[:, j]
        filtered = np.array([
            np.median(values[max(0, k-1):k+2]) for k in range(len(values))
        ])
        output[good, j] = np.interp(positions[good], timestamps, filtered)
    output[(output[:, 2] < MIN_FACE_PIXELS) | (output[:, 3] < MIN_FACE_PIXELS)] = np.nan
    return output


def score_video_faces(
    source: Path, start: int, end: int, fps: float, face_rows: list[list[tuple]]
) -> tuple[np.ndarray, np.ndarray]:
    """Sample both faces on the same frame grid, returning lip-motion scores."""
    import cv2

    interval = max(1, round(fps / SAMPLES_PER_SECOND))
    positions = np.arange(start, end, interval, dtype=int)
    paths = [face_path(rows, positions, fps) for rows in face_rows]
    scores = np.full((len(positions), len(paths)), np.nan)
    if any(np.isfinite(path[:, 0]).sum() < 5 for path in paths):
        return positions, scores
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        return positions, scores
    previous = [None] * len(paths)
    try:
        # Seeking once per shot, then advancing sequentially preserves the grid.
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start) and start != 0:
            return positions, scores
        k = 0
        for frame_number in range(start, end):
            if frame_number != positions[k]:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for j, path in enumerate(paths):
                box = path[k]
                if not np.isfinite(box).all():
                    previous[j] = None
                    continue
                x, y, w, h = box
                if x < 0 or y < 0 or x+w > gray.shape[1] or y+h > gray.shape[0]:
                    previous[j] = None
                    continue
                patch = cv2.getRectSubPix(
                    gray, (max(1, round(w)), max(1, round(h))),
                    (float(x + (w-1)/2), float(y + (h-1)/2)),
                )
                patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
                if previous[j] is not None:
                    scores[k, j] = aligned_mouth_motion(previous[j], patch)
                previous[j] = patch
            k += 1
            if k >= len(positions):
                break
    finally:
        cap.release()
    return positions, scores


def expand_selection(positions: np.ndarray, selected: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Hold each analysis decision until the next sample."""
    if not len(positions):
        return np.full(len(frames), -1, dtype=int)
    index = np.clip(np.searchsorted(positions, frames, side="right") - 1, 0, len(positions)-1)
    return selected[index]
