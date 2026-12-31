"""Steady vertical framing with per-shot face and person tracking.
Put this file beside input.mp4 and run: python test_reframe_smooth.py
Requires OpenCV, NumPy, FFmpeg, PyTorch, and torchvision.
The first run downloads the pretrained person model; inference is local.
"""
from pathlib import Path
import math
import re
import subprocess

import cv2
import numpy as np

# Camera tuning. All distances/speeds use the vertical crop's width.
DEAD_ZONE = 0.14
CAMERA_SPEED = 0.35
CAMERA_SMOOTHNESS = 0.60
DETECTIONS_PER_SECOND = 8
SCENE_THRESHOLD = 0.23
IGNORE_BARS_FOR_DETECTION = True
PERSON_DETECTIONS_PER_SECOND = 4
PERSON_CONFIDENCE = 0.48
PRESERVE_WIDE_SHOTS = True
OUTPUT_WIDTH, OUTPUT_HEIGHT = 720, 1280

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input.mp4"
OUTPUT = ROOT / "smooth_vertical_fixed.mp4"


def detect_scene_cuts(fps):
    """FFmpeg finds hard cuts at full frame rate, before face analysis."""
    print("Detecting scene changes...", flush=True)
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(INPUT), "-an",
         "-vf", f"scale=320:-2,select='gt(scene,{SCENE_THRESHOLD})',showinfo",
         "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", check=True,
    )
    times = re.findall(r"\bpts_time:([0-9.eE+-]+)", result.stderr)
    cuts = sorted({0, *(round(float(t) * fps) for t in times)})
    print(f"Found {len(cuts) - 1} scene changes.", flush=True)
    return set(cuts)


def picture_bounds(width, height, fps, frame_count):
    """Find active picture bounds for detection only."""
    if not IGNORE_BARS_FOR_DETECTION or frame_count < 2:
        return 0, height
    cap = cv2.VideoCapture(str(INPUT))
    bounds = []
    for index in np.linspace(0, frame_count - 1, 15, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # A bar must be nearly black over almost its whole width.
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
    # Round to even coordinates and keep two pixels away from each bar.
    top = int(top // 2 * 2 + 2)
    bottom = int((height - lower) // 2 * 2 - 2)
    return top, bottom


def overlap(a, b):
    ax, ay, aw, ah, _ = a
    bx, by, bw, bh, _ = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(1, aw * ah + bw * bh - inter)


def find_faces(frame, frontal, profile, top, bottom):
    picture = frame[top:bottom]
    scale = min(1.0, 800 / picture.shape[1])
    small = cv2.resize(picture, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    candidates = []
    # Frontal faces plus left- and right-facing profiles.
    for detector, view, flipped, confidence in [
        (frontal, gray, False, 1.0),
        (profile, gray, False, 0.8),
        (profile, cv2.flip(gray, 1), True, 0.8),
    ]:
        faces = detector.detectMultiScale(
            view, scaleFactor=1.1, minNeighbors=5, minSize=(22, 22))
        for x, y, w, h in faces:
            if flipped:
                x = gray.shape[1] - x - w
            candidates.append((x / scale, y / scale + top,
                               w / scale, h / scale, confidence))
    # Prefer frontal detections when a profile and frontal box overlap.
    unique = []
    for box in sorted(candidates, key=lambda b: (b[4], b[2] * b[3]), reverse=True):
        if not any(overlap(box, prior) > 0.25 for prior in unique):
            unique.append(box)
    return unique


def dominant_track(samples, width, crop_width, fps):
    """Find the most persistent visible face in a shot, not the last detection."""
    tracks = []
    for frame_index, boxes in samples:
        observations = []
        for x, y, w, h, confidence in boxes:
            observations.append((frame_index, x + w / 2, y + h / 2, w, h, confidence))
        matches = []
        for oi, obs in enumerate(observations):
            for ti, track in enumerate(tracks):
                last = track[-1]
                elapsed = (frame_index - last[0]) / fps
                if elapsed > 3.0 or elapsed <= 0:
                    continue
                ratio = obs[3] / max(1, last[3])
                if not 0.4 <= ratio <= 2.5:
                    continue
                # A brief head turn is allowed without changing subjects.
                gate = min(width * 0.22, crop_width * 0.4 + width * 0.06 * elapsed)
                dx, dy = abs(obs[1] - last[1]), abs(obs[2] - last[2])
                if dx <= gate and dy <= max(45, last[4] * 1.2):
                    matches.append((dx / gate + dy / max(45, last[4])
                                    + 0.4 * abs(math.log(ratio)), ti, oi))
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

    def score(track):
        arr = np.asarray(track, dtype=float)
        # Persistence matters more than a single large detection.
        size_weight = np.clip(np.sqrt(arr[:, 3] * arr[:, 4]) / (width * 0.08), 0.5, 2.0)
        return float(np.sum(arr[:, 5] * size_weight))

    best = max(tracks, key=score)
    if len(best) < 2:
        return None  # Don't chase a one-off false detection.

    # Merge separated track fragments only when their position and size agree.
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
        if (abs(a[1] - b[1]) < crop_width * 0.5
                and abs(a[2] - b[2]) < max(a[4], b[4])
                and 0.5 < a[3] / b[3] < 2):
            selected.extend(track)
    return np.asarray(sorted(selected, key=lambda p: p[0]), dtype=float)


def median_filter(values, radius):
    return np.array([np.median(values[max(0, i - radius):i + radius + 1])
                     for i in range(len(values))])


def smooth_path(target, subject_w, width, crop_width, fps):
    """Plan the whole shot together so a pan can stop without overshooting."""
    half = crop_width / 2
    x = np.clip(np.asarray(target, dtype=float), half, width - half)
    if len(x) < 2:
        return x

    def blur(data, seconds):
        sigma = max(0.5, seconds * fps)
        radius = min(len(data)-1, math.ceil(sigma * 3))
        kernel = np.exp(-0.5 * (np.arange(-radius, radius+1) / sigma)**2)
        return np.convolve(np.pad(data, radius, mode="edge"),
                           kernel / kernel.sum(), mode="valid")

    x = blur(x, 0.09)
    # Keep still when the subject stays near a single comfortable composition.
    slack = np.clip((crop_width - np.asarray(subject_w, float)) * 0.35,
                    0.025 * crop_width, DEAD_ZONE * crop_width)
    lo, hi = x - slack, x + slack
    if lo.max() <= hi.min():
        return np.full(len(x), np.clip(np.median(x), lo.max(), hi.min()))

    # Forward and reverse holds remove small movements without a one-way lag.
    def hold(indices):
        result = np.empty_like(x)
        center = x[indices[0]]
        for i in indices:
            center = min(max(center, lo[i]), hi[i])
            result[i] = center
        return result

    stable = (hold(range(len(x))) + hold(range(len(x)-1, -1, -1))) / 2
    # Ease normal movements. During fast action, stay closer to the subject.
    speed = max(0.05, CAMERA_SPEED)
    seconds = CAMERA_SMOOTHNESS * 0.45 * (0.35 / speed)**0.5
    path = blur(stable, seconds)
    path = np.clip(path, lo, hi)
    return np.clip(blur(path, 0.075), half, width - half)


class PersonDetector:
    """Torchvision's COCO detector, running on this computer only."""
    def __init__(self):
        try:
            import torch
            from torchvision.models.detection import (
                fasterrcnn_mobilenet_v3_large_320_fpn,
                FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            )
        except (ImportError, RuntimeError, OSError) as exc:
            raise RuntimeError(
                "The person detector needs matching PyTorch and torchvision installations. "
                "Run: python -m pip install torchvision. If that fails, keep V2 and send the error."
            ) from exc
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading person detection model on {self.device} (first run downloads weights)...", flush=True)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        try:
            self.model = fasterrcnn_mobilenet_v3_large_320_fpn(
                weights=weights, box_score_thresh=PERSON_CONFIDENCE).eval().to(self.device)
        except Exception as exc:
            raise RuntimeError("Could not load the local person model. Check the first-run download and your PyTorch installation.") from exc
        self.person_label = weights.meta["categories"].index("person")

    def find(self, frame, top, bottom):
        torch = self.torch
        rgb = cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        image = image.to(device=self.device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            result = self.model([image])[0]
        labels = result["labels"].detach().cpu().numpy()
        scores = result["scores"].detach().cpu().numpy()
        boxes = result["boxes"].detach().cpu().numpy()
        found = []
        for label, score, box in zip(labels, scores, boxes):
            if label != self.person_label or score < PERSON_CONFIDENCE:
                continue
            x1, y1, x2, y2 = map(float, box)
            x1, x2 = np.clip([x1, x2], 0, frame.shape[1])
            y1, y2 = np.clip([y1, y2], 0, bottom - top)
            if x2 - x1 >= 18 and y2 - y1 >= 28:
                found.append((float(x1), float(y1 + top), float(x2 - x1),
                              float(y2 - y1), float(score)))
        return found


def assign_faces(people, faces):
    """Match a face to its own body; do not follow background face-like patterns."""
    pairs = []
    for pi, (px, py, pw, ph, ps) in enumerate(people):
        for fi, (fx, fy, fw, fh, fs) in enumerate(faces):
            cx, cy = fx + fw / 2, fy + fh / 2
            if (px - 0.08 * pw <= cx <= px + pw * 1.08
                    and py - 0.12 * ph <= cy <= py + ph * 0.65
                    and fw <= pw * 1.12 and fh <= ph * 0.85):
                distance = abs(cx - (px + pw / 2)) / max(pw, 1)
                distance += 0.5 * abs(cy - (py + ph * 0.18)) / max(ph, 1)
                pairs.append((distance - 0.15 * fs, pi, fi))
    assigned, used = {}, set()
    for _, pi, fi in sorted(pairs):
        if pi not in assigned and fi not in used:
            assigned[pi] = faces[fi]
            used.add(fi)
    return assigned


def box_center(box):
    return np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])


def person_tracks(samples, fps, width, picture_height):
    """Keep separate person tracks within each shot using box overlap and continuity."""
    tracks = []
    for frame, people, faces in samples:
        if people is None:
            continue  # person model runs at a lower rate than the face detector
        faces_by_person = assign_faces(people, faces)
        obs = [(frame, box, faces_by_person.get(i)) for i, box in enumerate(people)]
        matches = []
        for oi, (_, box, _) in enumerate(obs):
            for ti, track in enumerate(tracks):
                previous_frame, previous, _ = track[-1]
                elapsed = (frame - previous_frame) / fps
                if elapsed <= 0 or elapsed > 2.0:
                    continue
                ratio = box[3] / max(1, previous[3])
                if not 0.45 <= ratio <= 2.2:
                    continue
                delta = np.abs(box_center(box) - box_center(previous))
                iou = overlap(box, previous)
                gx = min(width * 0.24, max(box[2], previous[2]) * 0.55 + width * 0.08 * elapsed)
                gy = max(picture_height * 0.12, previous[3] * 0.5)
                if iou > 0.10 or (delta[0] <= gx and delta[1] <= gy):
                    cost = 1.0 - iou + 0.6 * delta[0] / max(gx, 1) + 0.3 * delta[1] / max(gy, 1)
                    matches.append((cost, ti, oi))
        used_t, used_o = set(), set()
        for _, ti, oi in sorted(matches):
            if ti not in used_t and oi not in used_o:
                tracks[ti].append(obs[oi]); used_t.add(ti); used_o.add(oi)
        for oi, row in enumerate(obs):
            if oi not in used_o:
                tracks.append([row])
    # Ignore fleeting low-confidence detections, but permit one strong detection on a very short shot.
    expected = sum(people is not None for _, people, _ in samples)
    return [t for t in tracks if len(t) >= 2 or (expected <= 2 and t[0][1][4] >= 0.8)]


def track_rank(track, picture_height):
    face_fraction = sum(face is not None for _, _, face in track) / len(track)
    h = np.median([b[3] for _, b, _ in track]) / picture_height
    confidence = np.mean([b[4] for _, b, _ in track])
    return (len(track) ** 0.8) * confidence * (0.7 + min(h, 1.0)) * (1 + 2.2 * face_fraction)


def box_series(track, frames):
    times = [row[0] for row in track]
    boxes = np.asarray([row[1][:4] for row in track], dtype=float)
    return np.stack([np.interp(frames, times, median_filter(boxes[:, j], 1)) for j in range(4)], axis=1)


def group_tracks(tracks, primary, picture_height, sample_count):
    """A wide shot may need two or more persistent people in the composition.
    Close-up over-the-shoulder shots still prioritize the visible face.
    """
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
        similar_size = min(p_height, o_height) >= 0.40 * max(p_height, o_height)
        wide = max(p_height, o_height) <= picture_height * 0.88
        two_visible_faces = min(p_face, o_face) >= 0.40 and max(p_height, o_height) <= picture_height * 0.95
        if similar_size and (wide or two_visible_faces):
            group.append(other)
    return group


def single_person_target(track, samples, frames, picture_height, fps):
    """Fill temporary face gaps using a body anchor and learned face offset."""
    boxes = box_series(track, frames)
    body_x = boxes[:, 0] + boxes[:, 2] / 2
    matched = [(b, face) for _, b, face in track if face is not None]
    if matched:
        offset_ratio = float(np.median([(f[0] + f[2]/2 - b[0] - b[2]/2) / max(b[2], 1)
                                       for b, f in matched]))
        face_ratio = float(np.median([f[2] / max(b[2], 1) for b, f in matched]))
    else:
        offset_ratio, face_ratio = 0.0, 0.35
    offset_ratio = np.clip(offset_ratio, -0.35, 0.35)
    target = body_x + boxes[:, 2] * offset_ratio
    span = np.minimum(boxes[:, 2] * np.clip(face_ratio, 0.12, 0.95), picture_height * 0.9)
    # Use high-frequency face observations when they plausibly belong to this person.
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
        # Blend in the face location only near a real observation.
        face_x = np.interp(frames, fi, median_filter(np.array(fx), 2))
        face_w = np.interp(frames, fi, median_filter(np.array(fw), 2))
        nearest = np.searchsorted(fi, frames)
        left = np.asarray(fi)[np.clip(nearest - 1, 0, len(fi) - 1)]
        right = np.asarray(fi)[np.clip(nearest, 0, len(fi) - 1)]
        distance = np.minimum(abs(frames - left), abs(frames - right))
        # Face estimates are trusted at the observed frame, then fade to body estimates.
        weight = np.clip(1 - distance / max(3, fps * 0.40), 0, 1) * 0.85
        target = target * (1 - weight) + face_x * weight
        span = span * (1 - weight) + face_w * weight
    return target, span


def plan_shot(start, end, samples, width, crop_width, picture_height, fps):
    frames = np.arange(start, end)
    tracks = person_tracks(samples, fps, width, picture_height)
    if not tracks:
        face_track = dominant_track([(i, faces) for i, _, faces in samples], width, crop_width, fps)
        if face_track is None:
            # No reliable subject. Hold a fixed center crop.
            return np.full(len(frames), width / 2), crop_width, "center hold"
        target = np.interp(frames, face_track[:, 0], median_filter(face_track[:, 1], 2))
        span = np.interp(frames, face_track[:, 0], median_filter(face_track[:, 3], 2))
        mode = "face fallback"
    else:
        primary = max(tracks, key=lambda t: track_rank(t, picture_height))
        group = group_tracks(tracks, primary, picture_height,
                             sum(people is not None for _, people, _ in samples)) if PRESERVE_WIDE_SHOTS else [primary]
        if len(group) > 1:
            series = np.stack([box_series(t, frames) for t in group])
            left = np.min(series[:, :, 0], axis=0)
            right = np.max(series[:, :, 0] + series[:, :, 2], axis=0)
            target, span = (left + right) / 2, right - left
            mode = f"group framing ({len(group)} people)"
        else:
            target, span = single_person_target(primary, samples, frames, picture_height, fps)
            mode = "face + body tracking" if any(r[2] is not None for r in primary) else "body tracking"

    # Use a modest, constant extra margin only for a group that can fit.
    view = crop_width
    if mode.startswith("group"):
        needed = float(np.percentile(span, 90))
        if needed > crop_width * 1.36:
            target, span = single_person_target(primary, samples, frames, picture_height, fps)
            mode = "primary subject"
        elif needed > crop_width * 0.94:
            view = min(width, round(crop_width * 1.25))
    return smooth_path(target, span, width, view, fps), view, mode


def render_frame(frame, center, view_width, crop_width, y1, crop_height):
    # Subpixel sampling avoids rounding every pan to whole source pixels.
    crop = cv2.getRectSubPix(frame, (int(view_width), int(crop_height)),
                             (float(center - 0.5), float(y1 + (crop_height-1)/2)))
    h = min(OUTPUT_HEIGHT, round(OUTPUT_HEIGHT * crop_width / view_width))
    scaled = cv2.resize(crop, (OUTPUT_WIDTH, h), interpolation=cv2.INTER_CUBIC)
    if h == OUTPUT_HEIGHT:
        return scaled
    pad = (OUTPUT_HEIGHT - h) // 2
    return cv2.copyMakeBorder(scaled, pad, OUTPUT_HEIGHT - h - pad, 0, 0,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(f"Put input.mp4 beside this Python file: {INPUT}")
    cap = cv2.VideoCapture(str(INPUT))
    if not cap.isOpened():
        raise RuntimeError("Could not open input.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("Invalid source video dimensions or frame rate.")

    top, bottom = picture_bounds(width, height, fps, reported_count)
    unit = min(width // 9, height // 16)
    if unit < 1:
        raise RuntimeError("Video is too small to crop.")
    crop_width, crop_height = unit * 9, unit * 16
    y1 = (height - crop_height) // 2
    cuts = detect_scene_cuts(fps)

    frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    if frontal.empty() or profile.empty():
        raise RuntimeError("OpenCV's bundled frontal/profile face detectors are missing.")

    detector = PersonDetector()
    interval = max(1, round(fps / DETECTIONS_PER_SECOND))
    person_every = max(1, round(DETECTIONS_PER_SECOND / PERSON_DETECTIONS_PER_SECOND))
    print(f"Picture area: {width}x{bottom-top} (black borders ignored for detection: {top > 0 or bottom < height})", flush=True)
    shot_samples = []
    current_start = 0
    samples = []
    frame_index = 0
    print("Analyzing people and faces in each scene...", flush=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index in cuts and frame_index > 0:
            shot_samples.append((current_start, frame_index, samples))
            current_start, samples = frame_index, []
        if (frame_index - current_start) % interval == 0:
            faces = find_faces(frame, frontal, profile, top, bottom)
            sample_index = (frame_index - current_start) // interval
            people = detector.find(frame, top, bottom) if sample_index % person_every == 0 else None
            samples.append((frame_index, people, faces))
        if frame_index % max(1, round(fps * 5)) == 0:
            print(f"Analyzed {frame_index / fps:.0f} seconds...", flush=True)
        frame_index += 1
    cap.release()
    if frame_index == 0:
        raise RuntimeError("No video frames decoded.")
    shot_samples.append((current_start, frame_index, samples))

    path = np.empty(frame_index, dtype=float)
    view_widths = np.empty(frame_index, dtype=int)
    for start, end, observations in shot_samples:
        planned, view, mode = plan_shot(start, end, observations, width, crop_width, bottom - top, fps)
        path[start:end] = planned
        view_widths[start:end] = view
        print(f"Scene {start / fps:.2f}-{end / fps:.2f}s: {mode}", flush=True)

    print("Rendering smooth vertical video...", flush=True)
    temp = OUTPUT.with_name(OUTPUT.stem + "_partial.mp4")
    cap = cv2.VideoCapture(str(INPUT))
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
               "-r", str(fps), "-i", "pipe:0", "-i", str(INPUT),
               "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
               str(temp)]
    rendered = 0
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for center, view in zip(path, view_widths):
            ok, frame = cap.read()
            if not ok:
                break
            vertical = render_frame(frame, center, view, crop_width, y1, crop_height)
            process.stdin.write(vertical.tobytes())
            rendered += 1
            if rendered % max(1, round(fps * 5)) == 0:
                print(f"Rendered {rendered / fps:.0f} seconds...", flush=True)
        process.stdin.close()
        if process.wait() != 0 or rendered != len(path):
            raise RuntimeError("Rendering failed or did not complete.")
        temp.replace(OUTPUT)
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        temp.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
    print(f"Completed! Your video is saved as {OUTPUT.name}", flush=True)


if __name__ == "__main__":
    print("Starting smooth reframe...", flush=True)
    main()
