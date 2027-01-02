"""Shot-aware smart reframing with face and person tracking."""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from prompt_video_editor.media import ensure_binary

DEAD_ZONE = 0.14
CAMERA_SPEED = 0.35
CAMERA_SMOOTHNESS = 0.60
DETECTIONS_PER_SECOND = 8
SCENE_THRESHOLD = 0.23
IGNORE_BARS_FOR_DETECTION = True
PERSON_DETECTIONS_PER_SECOND = 4
PERSON_CONFIDENCE = 0.48
PRESERVE_WIDE_SHOTS = True
BALL_CANDIDATE_SCORE = 0.25  # Weak detections only count with repeated evidence.
Box = tuple[float, float, float, float, float]
HeadHints = dict[int, list[tuple[Box, float, float]]]
BallSamples = list[tuple[int, list[Box]]]

ASPECT_SPECS: dict[str, tuple[int, int, int, int]] = {
    "9:16": (9, 16, 1080, 1920),
    "1:1": (1, 1, 1080, 1080),
}


@dataclass(frozen=True)
class CropGeometry:
    """Source crop window and target render dimensions for reframing."""

    crop_width: int
    crop_height: int
    output_width: int
    output_height: int
    y1: int


def compute_crop_geometry(
    width: int,
    height: int,
    aspect_ratio: str = "9:16",
    top: int = 0,
    bottom: int | None = None,
    output_size: tuple[int, int] | None = None,
) -> CropGeometry:
    """Compute crop and output dimensions for 9:16 or 1:1 reframing."""
    if aspect_ratio not in ASPECT_SPECS:
        supported = ", ".join(ASPECT_SPECS)
        raise ValueError(
            f"Unsupported reframe aspect ratio {aspect_ratio!r}. Expected one of: {supported}."
        )
    if width <= 0 or height <= 0:
        raise ValueError("Source video dimensions must be positive.")

    ar_w, ar_h, default_ow, default_oh = ASPECT_SPECS[aspect_ratio]
    active_bottom = height if bottom is None else bottom
    active_height = active_bottom - top
    if active_height <= 0:
        active_top, active_height = 0, height
    else:
        active_top = top

    unit = min(width // ar_w, active_height // ar_h)
    if unit < 1:
        unit = min(width // ar_w, height // ar_h)
        active_top, active_height = 0, height
    if unit < 1:
        raise RuntimeError("Video is too small to crop to target aspect ratio.")

    crop_width = unit * ar_w
    crop_height = unit * ar_h
    y1 = active_top + (active_height - crop_height) // 2

    if output_size is not None:
        out_w, out_h = output_size
    else:
        # Preserve source resolution up to 1080p standard social sizes without downscaling 1080p to 720p.
        out_w, out_h = default_ow, default_oh
        if crop_width >= default_ow and crop_height >= default_oh:
            out_w, out_h = default_ow, default_oh

    out_w = max(2, out_w - (out_w % 2))
    out_h = max(2, out_h - (out_h % 2))
    return CropGeometry(
        crop_width=crop_width,
        crop_height=crop_height,
        output_width=out_w,
        output_height=out_h,
        y1=y1,
    )


def detect_scene_cuts(input_path: Path, fps: float, scene_threshold: float = SCENE_THRESHOLD) -> set[int]:
    """Use FFmpeg to detect hard scene cuts at full frame rate."""
    print("Detecting scene changes...", flush=True)
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-i", str(input_path), "-an",
            "-vf", f"scale=320:-2,select='gt(scene,{scene_threshold})',showinfo",
            "-f", "null", "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    times = re.findall(r"\bpts_time:([0-9.eE+-]+)", result.stderr)
    cuts = sorted({0, *(round(float(t) * fps) for t in times)})
    print(f"Found {len(cuts) - 1} scene changes.", flush=True)
    return set(cuts)


def picture_bounds(
    input_path: Path,
    width: int,
    height: int,
    frame_count: int,
    ignore_bars: bool = IGNORE_BARS_FOR_DETECTION,
) -> tuple[int, int]:
    """Find active picture bounds to ignore persistent black letterbox bars."""
    if not ignore_bars or frame_count < 2:
        return 0, height
    cap = cv2.VideoCapture(str(input_path))
    bounds = []
    for index in np.linspace(0, frame_count - 1, 15, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dark = (gray < 20).mean(axis=1) > 0.98
        top, bottom = 0, height
        while top < height // 4 and dark[top]:
            top += 1
        while bottom > 3 * height // 4 and dark[bottom - 1]:
            bottom -= 1
        bounds.append((top, height - bottom))
    cap.release()
    if len(bounds) < 5:
        return 0, height
    top, lower = np.percentile(bounds, 10, axis=0).astype(int)
    if min(top, lower) < 8 or abs(top - lower) > height * 0.05:
        return 0, height
    top = int(top // 2 * 2 + 2)
    bottom = int((height - lower) // 2 * 2 - 2)
    return top, bottom


def overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Compute intersection-over-union between two (x, y, w, h, ...) boxes."""
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(1.0, aw * ah + bw * bh - inter)


def find_faces(
    frame: np.ndarray,
    frontal: cv2.CascadeClassifier,
    profile: cv2.CascadeClassifier,
    top: int,
    bottom: int,
) -> list[tuple[float, float, float, float, float]]:
    """Detect frontal and left/right profile faces within [top:bottom]."""
    picture = frame[top:bottom]
    scale = min(1.0, 800 / picture.shape[1])
    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    candidates = []
    for detector, view, flipped, confidence in [
        (frontal, gray, False, 1.0),
        (profile, gray, False, 0.8),
        (profile, cv2.flip(gray, 1), True, 0.8),
    ]:
        faces = detector.detectMultiScale(
            view, scaleFactor=1.1, minNeighbors=5, minSize=(22, 22)
        )
        for x, y, w, h in faces:
            if flipped:
                x = gray.shape[1] - x - w
            candidates.append((x / scale, y / scale + top, w / scale, h / scale, confidence))
    unique: list[tuple[float, float, float, float, float]] = []
    for box in sorted(candidates, key=lambda b: (b[4], b[2] * b[3]), reverse=True):
        if not any(overlap(box, prior) > 0.25 for prior in unique):
            unique.append(box)
    return unique


def dominant_track(
    samples: list[tuple[int, list[tuple[float, float, float, float, float]]]],
    width: int,
    crop_width: int,
    fps: float,
) -> np.ndarray | None:
    """Find the most persistent visible face track within a shot."""
    tracks: list[list[tuple[int, float, float, float, float, float]]] = []
    for frame_index, boxes in samples:
        observations = [
            (frame_index, x + w / 2, y + h / 2, w, h, confidence)
            for x, y, w, h, confidence in boxes
        ]
        matches = []
        for oi, obs in enumerate(observations):
            for ti, track in enumerate(tracks):
                last = track[-1]
                elapsed = (frame_index - last[0]) / fps
                if elapsed > 3.0 or elapsed <= 0:
                    continue
                ratio = obs[3] / max(1.0, last[3])
                if not 0.4 <= ratio <= 2.5:
                    continue
                gate = min(width * 0.22, crop_width * 0.4 + width * 0.06 * elapsed)
                dx, dy = abs(obs[1] - last[1]), abs(obs[2] - last[2])
                if dx <= gate and dy <= max(45.0, last[4] * 1.2):
                    matches.append(
                        (dx / gate + dy / max(45.0, last[4]) + 0.4 * abs(math.log(ratio)), ti, oi)
                    )
        used_tracks, used_obs = set(), set()
        for _, ti, oi in sorted(matches):
            if ti in used_tracks or oi in used_obs:
                continue
            tracks[ti].append(observations[oi])
            used_tracks.add(ti)
            used_obs.add(oi)
        for oi, obs in enumerate(observations):
            if oi not in used_obs:
                tracks.append([obs])

    if not tracks:
        return None

    def score(track: list[tuple[int, float, float, float, float, float]]) -> float:
        arr = np.asarray(track, dtype=float)
        size_weight = np.clip(np.sqrt(arr[:, 3] * arr[:, 4]) / (width * 0.08), 0.5, 2.0)
        return float(np.sum(arr[:, 5] * size_weight))

    best = max(tracks, key=score)
    if len(best) < 2:
        return None

    selected = list(best)
    for track in sorted(tracks, key=score, reverse=True):
        if track is best or len(track) < 2:
            continue
        selected.sort(key=lambda p: p[0])
        if track[-1][0] < selected[0][0]:
            a, b = track[-1], selected[0]
        elif track[0][0] > selected[-1][0]:
            a, b = selected[-1], track[0]
        else:
            continue
        if (
            abs(a[1] - b[1]) < crop_width * 0.5
            and abs(a[2] - b[2]) < max(a[4], b[4])
            and 0.5 < a[3] / b[3] < 2.0
        ):
            selected.extend(track)
    return np.asarray(sorted(selected, key=lambda p: p[0]), dtype=float)


def median_filter(values: np.ndarray, radius: int) -> np.ndarray:
    """Apply a simple sliding median filter over a 1D array."""
    return np.array(
        [np.median(values[max(0, i - radius) : i + radius + 1]) for i in range(len(values))]
    )


def smooth_path(
    target: np.ndarray,
    subject_w: np.ndarray | float,
    width: int,
    crop_width: int,
    fps: float,
) -> np.ndarray:
    """Plan a smooth, overshoot-free horizontal camera path for a shot."""
    half = crop_width / 2
    x = np.clip(np.asarray(target, dtype=float), half, width - half)
    if len(x) < 2:
        return x

    def blur(data: np.ndarray, seconds: float) -> np.ndarray:
        sigma = max(0.5, seconds * fps)
        radius = min(len(data) - 1, math.ceil(sigma * 3))
        kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        return np.convolve(
            np.pad(data, radius, mode="edge"),
            kernel / kernel.sum(),
            mode="valid",
        )

    x = blur(x, 0.09)
    slack = np.clip(
        (crop_width - np.asarray(subject_w, dtype=float)) * 0.35,
        0.025 * crop_width,
        DEAD_ZONE * crop_width,
    )
    lo, hi = x - slack, x + slack
    if lo.max() <= hi.min():
        return np.full(len(x), np.clip(np.median(x), lo.max(), hi.min()))

    def hold(indices: Any) -> np.ndarray:
        result = np.empty_like(x)
        center = x[indices[0]]
        for i in indices:
            center = min(max(center, lo[i]), hi[i])
            result[i] = center
        return result

    stable = (hold(range(len(x))) + hold(range(len(x) - 1, -1, -1))) / 2
    speed = max(0.05, CAMERA_SPEED)
    seconds = CAMERA_SMOOTHNESS * 0.45 * (0.35 / speed) ** 0.5
    path = blur(stable, seconds)
    path = np.clip(path, lo, hi)
    return np.clip(blur(path, 0.075), half, width - half)


def select_torch_device(torch_module: Any) -> Any:
    """Choose CUDA, Apple Silicon MPS, or CPU device."""
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    mps_backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch_module.device("mps")
    return torch_module.device("cpu")


class PersonDetector:
    """Local torchvision COCO person detector with CUDA/MPS/CPU support."""

    def __init__(self, confidence: float = PERSON_CONFIDENCE) -> None:
        try:
            import torch
            from torchvision.models.detection import (
                FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
                fasterrcnn_mobilenet_v3_large_320_fpn,
            )
        except (ImportError, RuntimeError, OSError) as exc:
            raise RuntimeError(
                "The person detector needs matching PyTorch and torchvision installations. "
                "Run: python -m pip install torch torchvision"
            ) from exc

        self.torch = torch
        self.confidence = confidence
        self.device = select_torch_device(torch)
        print(
            f"Loading person detection model on {self.device} (first run downloads weights)...",
            flush=True,
        )
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))

        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        try:
            self.model = (
                fasterrcnn_mobilenet_v3_large_320_fpn(
                    weights=weights, box_score_thresh=min(confidence, BALL_CANDIDATE_SCORE)
                )
                .eval()
                .to(self.device)
            )
        except Exception:
            if self.device.type != "cpu":
                self.device = torch.device("cpu")
                torch.set_num_threads(min(4, torch.get_num_threads()))
                self.model = (
                    fasterrcnn_mobilenet_v3_large_320_fpn(
                        weights=weights, box_score_thresh=min(confidence, BALL_CANDIDATE_SCORE)
                    )
                    .eval()
                    .to(self.device)
                )
            else:
                raise
        self.person_label = weights.meta["categories"].index("person")
        self.ball_label = weights.meta["categories"].index("sports ball")
        self.balls: list[Box] = []

    def find(
        self,
        frame: np.ndarray,
        top: int,
        bottom: int,
    ) -> list[tuple[float, float, float, float, float]]:
        """Detect person bounding boxes within frame[top:bottom]."""
        torch = self.torch
        rgb = cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)

        try:
            image = tensor.to(device=self.device, dtype=torch.float32).div_(255.0)
            with torch.inference_mode():
                result = self.model([image])[0]
        except RuntimeError:
            if self.device.type == "cpu":
                raise
            print(
                f"Warning: {self.device.type} inference failed; falling back to CPU.",
                flush=True,
            )
            self.device = torch.device("cpu")
            torch.set_num_threads(min(4, torch.get_num_threads()))
            self.model = self.model.to(self.device)
            image = tensor.to(device=self.device, dtype=torch.float32).div_(255.0)
            with torch.inference_mode():
                result = self.model([image])[0]

        labels = result["labels"].detach().cpu().numpy()
        scores = result["scores"].detach().cpu().numpy()
        boxes = result["boxes"].detach().cpu().numpy()
        found: list[tuple[float, float, float, float, float]] = []
        self.balls = []
        for label, score, box in zip(labels, scores, boxes, strict=True):
            ball = label == self.ball_label and score >= BALL_CANDIDATE_SCORE
            if not ball and (label != self.person_label or score < self.confidence):
                continue
            x1, y1, x2, y2 = map(float, box)
            x1, x2 = np.clip([x1, x2], 0, frame.shape[1])
            y1, y2 = np.clip([y1, y2], 0, bottom - top)
            if x2 - x1 >= 18 and y2 - y1 >= 28:
                (self.balls if ball else found).append(
                    (float(x1), float(y1 + top), float(x2 - x1), float(y2 - y1), float(score))
                )
        return found


def assign_faces(
    people: list[tuple[float, float, float, float, float]],
    faces: list[tuple[float, float, float, float, float]],
) -> dict[int, tuple[float, float, float, float, float]]:
    """Match detected faces to their containing person bounding boxes."""
    pairs = []
    for pi, (px, py, pw, ph, _ps) in enumerate(people):
        for fi, (fx, fy, fw, fh, fs) in enumerate(faces):
            cx, cy = fx + fw / 2, fy + fh / 2
            if (
                px - 0.08 * pw <= cx <= px + pw * 1.08
                and py - 0.12 * ph <= cy <= py + ph * 0.65
                and fw <= pw * 1.12
                and fh <= ph * 0.85
            ):
                distance = abs(cx - (px + pw / 2)) / max(pw, 1.0)
                distance += 0.5 * abs(cy - (py + ph * 0.18)) / max(ph, 1.0)
                pairs.append((distance - 0.15 * fs, pi, fi))
    assigned: dict[int, tuple[float, float, float, float, float]] = {}
    used: set[int] = set()
    for _, pi, fi in sorted(pairs):
        if pi not in assigned and fi not in used:
            assigned[pi] = faces[fi]
            used.add(fi)
    return assigned


def box_center(box: tuple[float, ...]) -> np.ndarray:
    """Return the (cx, cy) center of an (x, y, w, h, ...) box."""
    return np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])


def person_tracks(
    samples: list[tuple[int, Any, list[tuple[float, float, float, float, float]]]],
    fps: float,
    width: int,
    picture_height: int,
) -> list[list[tuple[int, tuple[float, float, float, float, float], Any]]]:
    """Associate person detections into continuous tracks within a shot."""
    tracks: list[list[tuple[int, tuple[float, float, float, float, float], Any]]] = []
    for frame, people, faces in samples:
        if people is None:
            continue
        faces_by_person = assign_faces(people, faces)
        obs = [(frame, box, faces_by_person.get(i)) for i, box in enumerate(people)]
        matches = []
        for oi, (_, box, _) in enumerate(obs):
            for ti, track in enumerate(tracks):
                previous_frame, previous, _ = track[-1]
                elapsed = (frame - previous_frame) / fps
                if elapsed <= 0 or elapsed > 0.65:
                    continue
                ratio = box[3] / max(1.0, previous[3])
                # Split tracks before matching a passer-by to an obscured person.
                width_ratio = box[2] / max(1.0, previous[2])
                if not 0.45 <= ratio <= 2.2 or not 0.55 <= width_ratio <= 1.82:
                    continue
                delta = np.abs(box_center(box) - box_center(previous))
                iou = overlap(box, previous)
                gx = min(width * 0.24, max(box[2], previous[2]) * 0.55 + width * 0.08 * elapsed)
                gy = max(picture_height * 0.12, previous[3] * 0.5)
                if iou > 0.10 or (delta[0] <= gx and delta[1] <= gy):
                    cost = (
                        1.0 - iou + 0.6 * delta[0] / max(gx, 1.0)
                        + 0.3 * delta[1] / max(gy, 1.0)
                        + 0.45 * abs(math.log(width_ratio)) + 0.3 * elapsed
                    )
                    matches.append((cost, ti, oi))
        used_t, used_o = set(), set()
        for _, ti, oi in sorted(matches):
            if ti not in used_t and oi not in used_o:
                tracks[ti].append(obs[oi])
                used_t.add(ti)
                used_o.add(oi)
        for oi, row in enumerate(obs):
            if oi not in used_o:
                tracks.append([row])
    expected = sum(people is not None for _, people, _ in samples)
    reliable = [t for t in tracks if len(t) >= 2 or (expected <= 2 and t[0][1][4] >= 0.8)]
    return reconnect_tracks(reliable, fps, width)


def reconnect_tracks(tracks: list[list[Any]], fps: float, width: int) -> list[list[Any]]:
    """Join strong, similarly sized fragments separated by a short occlusion."""
    linked: list[list[Any]] = []
    for part in tracks:
        start, box, _ = part[0]
        options = []
        for i, previous in enumerate(linked):
            stop, old, _ = previous[-1]
            gap = (start - stop) / fps
            if not 0 < gap <= 1.55 or min(box[4], old[4]) < 0.82:
                continue
            if min(len(previous), len(part)) < 3:
                continue
            wr, hr = box[2] / old[2], box[3] / old[3]
            if not 0.65 < wr < 1.55 or not 0.72 < hr < 1.38:
                continue
            dx, dy = abs(box_center(old) - box_center(box))
            if dx <= min(width * 0.2, old[2] * 0.95) and dy < old[3] * 0.32:
                options.append((dx / width + abs(math.log(wr)) + gap * 0.12, i))
        if options:
            linked[min(options)[1]].extend(part)
        else:
            linked.append(list(part))
    return linked


def track_rank(track: list[Any], picture_height: int) -> float:
    """Score a person track by persistence, confidence, size, and face visibility."""
    face_fraction = sum(face is not None for _, _, face in track) / len(track)
    h = np.median([b[3] for _, b, _ in track]) / picture_height
    confidence = np.mean([b[4] for _, b, _ in track])
    return float((len(track) ** 0.8) * confidence * (0.7 + min(h, 1.0)) * (1 + 2.2 * face_fraction))


def box_series(track: list[Any], frames: np.ndarray) -> np.ndarray:
    """Interpolate a track's bounding boxes across all frames in a shot."""
    times = [row[0] for row in track]
    boxes = np.asarray([row[1][:4] for row in track], dtype=float)
    return np.stack(
        [np.interp(frames, times, median_filter(boxes[:, j], 1)) for j in range(4)],
        axis=1,
    )


def group_tracks(
    tracks: list[list[Any]],
    primary: list[Any],
    picture_height: int,
    sample_count: int,
) -> list[list[Any]]:
    """Include secondary subjects when framing a persistent multi-person wide shot."""
    group = [primary]
    p_times = {row[0] for row in primary}
    p_height = float(np.median([row[1][3] for row in primary]))
    p_face = np.mean([row[2] is not None for row in primary])
    for other in tracks:
        if other is primary or len(other) < max(2, sample_count * 0.33):
            continue
        o_height = float(np.median([row[1][3] for row in other]))
        o_face = np.mean([row[2] is not None for row in other])
        common = len(p_times & {row[0] for row in other})
        if common < max(2, min(len(primary), len(other)) * 0.45):
            continue
        similar_size = min(p_height, o_height) >= 0.33 * max(p_height, o_height)
        wide = max(p_height, o_height) <= picture_height * 0.88
        two_visible_faces = (
            min(p_face, o_face) >= 0.40 and max(p_height, o_height) <= picture_height * 0.95
        )
        if similar_size and (wide or two_visible_faces):
            group.append(other)
    return group


def single_person_target(
    track: list[Any],
    samples: list[tuple[int, Any, list[tuple[float, float, float, float, float]]]],
    frames: np.ndarray,
    picture_height: int,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Track a single person using body boxes blended with face detections."""
    boxes = box_series(track, frames)
    body_x = boxes[:, 0] + boxes[:, 2] / 2
    matched = [(b, face) for _, b, face in track if face is not None]
    if len(matched) >= 2:
        offset_ratio = float(
            np.median(
                [(f[0] + f[2] / 2 - b[0] - b[2] / 2) / max(b[2], 1.0) for b, f in matched]
            )
        )
        face_ratio = float(np.median([f[2] / max(b[2], 1.0) for b, f in matched]))
    else:
        offset_ratio, face_ratio = 0.0, 0.35
    offset_ratio = float(np.clip(offset_ratio, -0.35, 0.35))
    target = body_x + boxes[:, 2] * offset_ratio
    span = np.minimum(boxes[:, 2] * np.clip(face_ratio, 0.12, 0.95), picture_height * 0.9)

    fi, fx, fw = [], [], []
    for index, _, faces in samples:
        k = index - int(frames[0])
        if 0 <= k < len(frames):
            b = tuple(boxes[k]) + (1.0,)
            assignment = assign_faces([b], faces)
            if 0 in assignment:
                face = assignment[0]
                fi.append(index)
                fx.append(face[0] + face[2] / 2)
                fw.append(face[2])
    if len(fi) >= 2:
        face_x = np.interp(frames, fi, median_filter(np.array(fx), 2))
        face_w = np.interp(frames, fi, median_filter(np.array(fw), 2))
        nearest = np.searchsorted(fi, frames)
        left = np.asarray(fi)[np.clip(nearest - 1, 0, len(fi) - 1)]
        right = np.asarray(fi)[np.clip(nearest, 0, len(fi) - 1)]
        distance = np.minimum(abs(frames - left), abs(frames - right))
        weight = np.clip(1 - distance / max(3.0, fps * 0.40), 0, 1) * 0.85
        target = target * (1 - weight) + face_x * weight
        span = span * (1 - weight) + face_w * weight
    return target, span


def head_hint(frame: np.ndarray, box: Box) -> tuple[float, float] | None:
    """Estimate head x and width in a large upper-body box, even from behind.

    Measure the contrast of the upper silhouette against both side margins.
    Only use the result if it persists over the track (see close_up_target).
    """
    x, y, w, h, _ = box
    if w < 0.76 * h or h < 0.42 * frame.shape[0]:
        return None
    left, right = max(0, round(x - 0.1 * w)), min(frame.shape[1], round(x + 1.1 * w))
    band = frame[round(y + 0.08 * h) : round(y + 0.39 * h), left:right]
    if not band.size:
        return None
    strip = cv2.resize(band, (100, 12), interpolation=cv2.INTER_AREA)
    col = np.median(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), axis=0)
    baseline = np.linspace(np.median(col[:7]), np.median(col[-7:]), len(col))
    contrast = np.convolve(col - baseline, np.ones(5) / 5, mode="same")
    regions = []
    for values in (contrast, -contrast):
        level = np.percentile(values, 92)
        if level < 16:
            continue
        edges = np.diff(np.r_[0, (values > level * 0.5).astype(int), 0])
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            if 14 <= b - a <= 68:
                regions.append((values[a:b].sum(), (a + b) / 2, b - a))
    if not regions:
        return None
    _, center, size = max(regions)
    scale = (right - left) / len(col)
    return float(left + center * scale), float(size * scale)


def close_up_target(track, hints: HeadHints, frames, fps, target, span):
    """Use a consistent silhouette to bridge missed face detections in close-ups."""
    rows = []
    for i, box, face in track:
        for parent, x, w in hints.get(i, ()):
            if parent != box:
                continue
            if face is not None and abs(face[0] + face[2] / 2 - x) < w * 0.45:
                x = 0.55 * x + 0.45 * (face[0] + face[2] / 2)
            rows.append((i, x, w))
            break
    if len(rows) < max(3, 0.65 * len(track)):
        return target, span, False
    t, x, w = np.asarray(rows).T
    size = np.median(w)
    # Drop isolated contrast peaks and reject unstable size estimates.
    good = (w > 0.65 * size) & (w < 1.5 * size)
    good &= abs(x - median_filter(x, 1)) < 0.48 * size
    if good.sum() < max(3, 0.6 * len(track)):
        return target, span, False
    t, x, w = t[good], x[good], w[good]
    if np.any(np.abs(np.diff(x)) > size * (0.42 + 2.8 * np.diff(t) / fps)):
        return target, span, False
    # A consistent face should win over a conflicting background feature.
    matches = [abs(f[0] + f[2] / 2 - np.interp(i, t, x)) for i, _, f in track if f is not None]
    if matches and np.median(matches) > size * 0.52:
        return target, span, False
    positions = np.searchsorted(t, frames)
    distance = np.minimum(
        abs(frames - t[np.maximum(0, positions - 1)]),
        abs(frames - t[np.minimum(len(t) - 1, positions)]),
    )
    blend = np.clip(2 - distance / (0.36 * fps), 0, 1)
    return (
        target * (1 - blend) + np.interp(frames, t, x) * blend,
        span * (1 - blend) + np.interp(frames, t, w) * blend,
        True,
    )


def ball_target(balls: BallSamples, frames, width, crop_width, picture_height, fps):
    """Recognize an insert shot of a large ball. Ignore incidental small balls."""
    candidates = [
        (
            i,
            [
                b
                for b in boxes
                if min(b[2:4]) >= picture_height * 0.37 and 0.72 <= b[2] / max(1, b[3]) <= 1.4
            ],
        )
        for i, boxes in balls
    ]
    if sum(bool(b) for _, b in candidates) < 3:
        return None
    track = dominant_track(candidates, width, crop_width, fps)
    if track is None or len(track) < max(3, len(balls) * 0.35):
        return None
    if np.max(track[:, 5]) < 0.45 or np.median(track[:, 5]) < 0.31:
        return None
    x = np.interp(frames, track[:, 0], median_filter(track[:, 1], 1))
    size = float(np.median(track[:, 3]))
    view = min(width, max(crop_width, round(size * 1.08)))
    return smooth_path(x, size, width, view, fps), view, "sports ball close-up"


def protect_close_up(planned, target, span, view, width, fps):
    """Limit lag near a fast turn without snapping to raw detections."""
    # The main camera path intentionally trails small movements. As a head
    # fills more of the crop, use a tighter, gently filtered travel limit.
    sigma = max(0.5, fps * 0.055)
    radius = math.ceil(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    center = np.convolve(np.pad(target, radius, mode="edge"), kernel / kernel.sum(), "valid")
    room = np.maximum(view * 0.02, (view - span) * 0.15)
    adjusted = center + room * np.tanh((planned - center) / room)
    return np.clip(adjusted, view / 2, width - view / 2)


def plan_shot(
    start: int,
    end: int,
    samples: list[tuple[int, Any, list[tuple[float, float, float, float, float]]]],
    width: int,
    crop_width: int,
    picture_height: int,
    fps: float,
    *,
    balls: BallSamples | None = None,
    hints: HeadHints | None = None,
) -> tuple[np.ndarray, int, str]:
    """Compute the camera center path, view width, and framing mode for one shot."""
    frames = np.arange(start, end)
    tracks = person_tracks(samples, fps, width, picture_height)
    if balls and not any(sum(f is not None for _, _, f in tr) >= 2 for tr in tracks):
        ball = ball_target(balls, frames, width, crop_width, picture_height, fps)
        if ball is not None:
            return ball
    if not tracks:
        face_track = dominant_track([(i, faces) for i, _, faces in samples], width, crop_width, fps)
        if face_track is None:
            return np.full(len(frames), width / 2), crop_width, "center hold"
        target = np.interp(frames, face_track[:, 0], median_filter(face_track[:, 1], 2))
        span = np.interp(frames, face_track[:, 0], median_filter(face_track[:, 3], 2))
        mode = "face fallback"
    else:
        primary = max(tracks, key=lambda t: track_rank(t, picture_height))
        group = (
            group_tracks(
                tracks,
                primary,
                picture_height,
                sum(people is not None for _, people, _ in samples),
            )
            if PRESERVE_WIDE_SHOTS
            else [primary]
        )
        if len(group) > 1:
            series = np.stack([box_series(t, frames) for t in group])
            left = np.min(series[:, :, 0], axis=0)
            right = np.max(series[:, :, 0] + series[:, :, 2], axis=0)
            target, span = (left + right) / 2, right - left
            mode = f"group framing ({len(group)} people)"
        else:
            target, span = single_person_target(primary, samples, frames, picture_height, fps)
            mode = (
                "face + body tracking"
                if any(r[2] is not None for r in primary)
                else "body tracking"
            )

            if hints:
                target, span, improved = close_up_target(primary, hints, frames, fps, target, span)
                if improved:
                    mode = "close-up head tracking"

    view = crop_width
    if mode.startswith("group"):
        # Keep a single scale for the shot. Allow for breathing room on both sides.
        view = min(width, max(crop_width, math.ceil(np.max(span) * 1.15)))
    planned = smooth_path(target, span, width, view, fps)
    if mode == "close-up head tracking":
        planned = protect_close_up(planned, target, span, view, width, fps)
    if mode.startswith("group"):
        room = np.maximum(0, (view - span) / 2)
        planned = np.clip(planned, target - room, target + room)
        planned = np.clip(planned, view / 2, width - view / 2)
    return planned, view, mode


def render_frame(
    frame: np.ndarray,
    center: float,
    view_width: int,
    geometry: CropGeometry,
) -> np.ndarray:
    """Extract a subpixel crop and resize/letterbox to the target output dimensions."""
    crop = cv2.getRectSubPix(
        frame,
        (int(view_width), int(geometry.crop_height)),
        (float(center - 0.5), float(geometry.y1 + (geometry.crop_height - 1) / 2)),
    )
    h = max(
        1,
        min(
            geometry.output_height,
            round(geometry.output_height * geometry.crop_width / view_width),
        ),
    )
    scaled = cv2.resize(crop, (geometry.output_width, h), interpolation=cv2.INTER_CUBIC)
    if h == geometry.output_height:
        return scaled
    pad = (geometry.output_height - h) // 2
    # A defocused extension fills the unused vertical space without stretching people.
    small = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
    center_width = max(2, round(96 * geometry.crop_width / view_width))
    left = (96 - center_width) // 2
    background = cv2.GaussianBlur(small[:, left : left + center_width], (0, 0), 5)
    background = cv2.convertScaleAbs(background, alpha=0.70)
    result = cv2.resize(background, (geometry.output_width, geometry.output_height))
    result[pad : pad + h] = scaled
    return result


def plan_conversation_shot(
    source: Path,
    start: int,
    end: int,
    samples: list[tuple[int, Any, list[Box]]],
    width: int,
    crop_width: int,
    picture_height: int,
    fps: float,
    group_path: np.ndarray,
    group_view: int,
    group_mode: str,
) -> tuple[np.ndarray, int | np.ndarray, str]:
    """Use optional speaker close-ups only in reliable two-person group shots."""
    from prompt_video_editor.speaker import (
        audio_energy_gate,
        expand_selection,
        read_audio,
        score_video_faces,
        select_speakers,
    )

    if end - start < fps * 3.0:
        return group_path, group_view, group_mode
    tracks = person_tracks(samples, fps, width, picture_height)
    if not tracks:
        return group_path, group_view, group_mode
    primary = max(tracks, key=lambda t: track_rank(t, picture_height))
    group = group_tracks(
        tracks, primary, picture_height,
        sum(people is not None for _, people, _ in samples),
    )
    # Start with two visible conversational subjects. No identity guesses for crowds.
    if len(group) != 2:
        return group_path, group_view, group_mode
    frames = np.arange(start, end)
    bodies = [box_series(track, frames) for track in group]
    # Order is only an internal track index, not a speaker identity.
    face_rows: list[list[tuple[int, Box]]] = [[], []]
    for index, _, faces in samples:
        if index < start or index >= end:
            continue
        k = index - start
        boxes = [tuple(body[k]) + (1.0,) for body in bodies]
        assignment = assign_faces(boxes, faces)
        for j, face in assignment.items():
            # A profile face or a tiny face cannot reliably indicate mouth motion.
            if face[4] >= 0.99 and min(face[2:4]) >= 30:
                face_rows[j].append((index, face))
    if min(map(len, face_rows)) < max(5, int(len(samples) * 0.30)):
        return group_path, group_view, group_mode + " (insufficient frontal faces)"
    audio = read_audio(source, start / fps, (end - start) / fps)
    if not len(audio):
        return group_path, group_view, group_mode + " (no usable audio)"
    positions, scores = score_video_faces(source, start, end, fps, face_rows)
    if len(positions) < 2:
        return group_path, group_view, group_mode
    gate = audio_energy_gate(audio, (positions - start) / fps)
    selected = select_speakers(scores, gate, fps / (positions[1] - positions[0]))
    choice = expand_selection(positions, selected, frames)
    if not np.any(choice >= 0):
        return group_path, group_view, group_mode + " (speaker uncertain)"
    output_path = group_path.copy()
    output_view = np.full(len(frames), group_view, dtype=int)
    # Model each subject independently across the shot, avoiding a pan crossing
    # the gap between speakers. Switch with a deliberate editorial cut.
    for j, track in enumerate(group):
        target, span = single_person_target(track, samples, frames, picture_height, fps)
        view = min(width, max(crop_width, math.ceil(np.percentile(span, 95) * 1.20)))
        centers = smooth_path(target, span, width, view, fps)
        centers = protect_close_up(centers, target, span, view, width, fps)
        mask = choice == j
        output_path[mask] = centers[mask]
        output_view[mask] = view
    boundaries = np.r_[0, np.flatnonzero(np.diff(choice) != 0) + 1, len(choice)]
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        if choice[a] >= 0:
            print(f"  Speaker close-up {choice[a] + 1}: "
                  f"{(start + a) / fps:.2f}-{(start + b) / fps:.2f}s", flush=True)
    return output_path, output_view, "active speaker / group fallback"


REFRAME_MODES = ("accurate", "fast", "speaker")


def reframe_video(
    input_path: str | Path = "input.mp4",
    output_path: str | Path = "smooth_vertical_fixed.mp4",
    aspect_ratio: str = "9:16",
    duration: float | None = None,
    output_size: tuple[int, int] | None = None,
    ignore_bars: bool = IGNORE_BARS_FOR_DETECTION,
    mode: str = "accurate",
) -> Path:
    """Reframe input_path to 9:16 or 1:1 with smooth subject tracking."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in REFRAME_MODES:
        raise ValueError(f"Invalid reframe mode {mode!r}. Expected one of {REFRAME_MODES}.")
    # The existing web UI passes "accurate". Allow a per-server launch toggle
    # until the frontend has a dedicated speaker option. Default stays unchanged.
    if normalized_mode == "accurate" and os.environ.get("PROMPTCUT_SPEAKER_MODE") == "1":
        normalized_mode = "speaker"
    use_speaker = normalized_mode == "speaker"
    if use_speaker:
        print("Active speaker framing (experimental) enabled.", flush=True)

    source = Path(input_path)
    destination = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Input video not found: {source}")

    ensure_binary("ffmpeg")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid source video dimensions or frame rate.")

    max_frames = None
    if duration is not None and duration > 0:
        max_frames = max(1, round(float(duration) * fps))

    analysis_count = min(reported_count, max_frames) if max_frames else reported_count
    top, bottom = picture_bounds(source, width, height, analysis_count, ignore_bars=ignore_bars)
    geometry = compute_crop_geometry(
        width,
        height,
        aspect_ratio=aspect_ratio,
        top=top,
        bottom=bottom,
        output_size=output_size,
    )
    cuts = detect_scene_cuts(source, fps)

    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    cv2_data = getattr(cv2, "data", None)
    frontal = None
    profile = None
    if cascade_cls is not None and cv2_data is not None:
        frontal = cascade_cls(cv2_data.haarcascades + "haarcascade_frontalface_default.xml")
        profile = cascade_cls(cv2_data.haarcascades + "haarcascade_profileface.xml")
        if frontal.empty() or profile.empty():
            frontal, profile = None, None
    if frontal is None or profile is None:
        print(
            "Warning: OpenCV Haar face detectors are unavailable (OpenCV <5 required); "
            "skipping Haar face detection.",
            flush=True,
        )

    detector = PersonDetector() if normalized_mode in ("accurate", "speaker") else None
    interval = max(1, round(fps / DETECTIONS_PER_SECOND))
    person_every = max(1, round(DETECTIONS_PER_SECOND / PERSON_DETECTIONS_PER_SECOND))
    print(
        f"Picture area: {width}x{bottom - top} "
        f"(black borders ignored for detection: {top > 0 or bottom < height}, mode={normalized_mode})",
        flush=True,
    )

    shot_samples = []
    balls: BallSamples = []
    hints: HeadHints = {}
    current_start = 0
    samples = []
    frame_index = 0
    print("Analyzing people and faces in each scene...", flush=True)
    while max_frames is None or frame_index < max_frames:
        if frame_index in cuts and frame_index > 0:
            shot_samples.append((current_start, frame_index, samples, balls, hints))
            current_start, samples = frame_index, []
            balls, hints = [], {}

        should_sample = (frame_index - current_start) % interval == 0
        if should_sample:
            ok, frame = cap.read()
            if not ok:
                break
            faces = (
                find_faces(frame, frontal, profile, top, bottom)
                if frontal is not None and profile is not None
                else []
            )
            sample_index = (frame_index - current_start) // interval
            people = (
                detector.find(frame, top, bottom)
                if detector is not None and sample_index % person_every == 0
                else None
            )
            if people is not None:
                balls.append((frame_index, getattr(detector, "balls", [])))
                for box in people:
                    hint = head_hint(frame, box)
                    if hint is not None:
                        hints.setdefault(frame_index, []).append((box, *hint))
            samples.append((frame_index, people, faces))
        else:
            # Skip full BGR decoding on frames that are not sampled in Pass 1.
            if not cap.grab():
                break

        if frame_index % max(1, round(fps * 5)) == 0:
            print(f"Analyzed {frame_index / fps:.0f} seconds...", flush=True)
        frame_index += 1
    cap.release()

    if frame_index == 0:
        raise RuntimeError("No video frames decoded.")
    shot_samples.append((current_start, frame_index, samples, balls, hints))

    path = np.empty(frame_index, dtype=float)
    view_widths = np.empty(frame_index, dtype=int)
    for start, end, observations, balls, hints in shot_samples:
        if end <= start:
            continue
        planned, view, mode = plan_shot(
            start, end, observations, width, geometry.crop_width, bottom - top, fps,
            balls=balls, hints=hints,
        )
        if use_speaker and mode.startswith("group framing"):
            try:
                planned, view, mode = plan_conversation_shot(
                    source, start, end, observations, width,
                    geometry.crop_width, bottom - top, fps, planned, view, mode,
                )
            except (cv2.error, OSError, subprocess.SubprocessError) as exc:
                print(f"Speaker analysis unavailable; keeping group framing: {exc}", flush=True)
        path[start:end] = planned
        view_widths[start:end] = view
        print(f"Scene {start / fps:.2f}-{end / fps:.2f}s: {mode}", flush=True)

    print("Rendering smooth reframed video...", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.stem + "_partial.mp4")
    cap = cv2.VideoCapture(str(source))
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{geometry.output_width}x{geometry.output_height}",
        "-r", str(fps), "-i", "pipe:0", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264",
        "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        str(temp),
    ]
    rendered = 0
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
    )
    if process.stdin is None:
        process.kill()
        process.wait()
        stderr_file.close()
        raise RuntimeError("Could not open FFmpeg stdin pipe.")
    try:
        for center, view in zip(path, view_widths, strict=True):
            ok, frame = cap.read()
            if not ok:
                break
            vertical = render_frame(frame, center, int(view), geometry)
            process.stdin.write(vertical.tobytes())
            rendered += 1
            if rendered % max(1, round(fps * 5)) == 0:
                print(f"Rendered {rendered / fps:.0f} seconds...", flush=True)
        process.stdin.close()
        exit_code = process.wait()
        stderr_file.seek(0)
        stderr_bytes = stderr_file.read()
        if exit_code != 0 or rendered != len(path):
            err_tail = stderr_bytes.decode(errors="replace")[-500:].strip()
            detail = f": {err_tail}" if err_tail else ""
            raise RuntimeError(
                f"Rendering failed or incomplete (rendered {rendered}/{len(path)} frames){detail}"
            )
        temp.replace(destination)
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        temp.unlink(missing_ok=True)
        raise
    finally:
        stderr_file.close()
        cap.release()

    print(f"Completed! Your video is saved as {destination.name}", flush=True)
    return destination


def main() -> None:
    """Run smart vertical reframing beside input.mp4."""
    print("Starting smooth reframe...", flush=True)
    reframe_video()
