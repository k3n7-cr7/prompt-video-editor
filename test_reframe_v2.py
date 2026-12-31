"""Local, shot-aware 9:16 reframing. No paid APIs or model downloads.
Put this file beside input.mp4 and run: python test_reframe_v2.py
Requires the same OpenCV, NumPy and FFmpeg setup as test_reframe.py.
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
REMOVE_BLACK_BARS = False  # Keep the previous crop for a fair comparison.
OUTPUT_WIDTH, OUTPUT_HEIGHT = 720, 1280

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input.mp4"
OUTPUT = ROOT / "smooth_vertical_v2.mp4"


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
    """Optional conservative removal of persistent horizontal black bars."""
    if not REMOVE_BLACK_BARS or frame_count < 2:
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


def camera_path(start, end, samples, width, crop_width, fps):
    """Plan a camera path independently for one shot."""
    count = end - start
    half = crop_width / 2
    track = dominant_track(samples, width, crop_width, fps)
    if track is None:
        return np.full(count, width / 2), False

    times, face_x, face_w = track[:, 0], track[:, 1], track[:, 3]
    face_x = median_filter(face_x, 2)
    face_w = median_filter(face_w, 2)
    frames = np.arange(start, end)
    target = np.interp(frames, times, face_x)
    subject_w = np.interp(frames, times, face_w)

    # Look ahead and behind inside the same shot: less lag, less jitter.
    sigma = max(1.0, fps * CAMERA_SMOOTHNESS * 0.45)
    radius = min(count - 1, max(1, math.ceil(3 * sigma)))
    if radius > 0:
        grid = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 * (grid / sigma) ** 2)
        kernel /= kernel.sum()
        target = np.convolve(np.pad(target, (radius, radius), mode="edge"),
                             kernel, mode="valid")

    target = np.clip(target, half, width - half)
    dead = crop_width * DEAD_ZONE
    # Static subjects: use one locked crop rather than continually recentering.
    anchor = float(np.clip(np.median(target), half, width - half))
    safe_margin = np.maximum(0, half - subject_w / 2 - crop_width * 0.04)
    if (np.max(abs(target - anchor)) <= dead
            and np.all(abs(target - anchor) <= safe_margin)):
        return np.full(count, anchor), True

    center = float(target[0])  # Instant reset exactly at the cut.
    velocity = 0.0
    base_speed = crop_width * CAMERA_SPEED   # pixels/second
    alpha = 1 - math.exp(-1 / (fps * max(0.01, CAMERA_SMOOTHNESS)))
    path = np.empty(count)
    path[0] = center
    for i in range(1, count):
        error = float(target[i] - center)
        # Narrow the dead zone if a large face is close to the crop edge.
        local_dead = min(dead, max(0, safe_margin[i] * 0.65))
        distance = max(0, abs(error) - local_dead)
        # Faster recovery only if the subject risks leaving the crop.
        risk = max(0, abs(error) - safe_margin[i] * 0.75)
        limit = base_speed + min(crop_width * 0.9, risk * 4)
        desired = math.copysign(min(limit, distance / 0.35), error)
        velocity += (desired - velocity) * alpha
        step = velocity / fps
        if abs(error) < abs(step) and error * step > 0:
            step, velocity = error, 0.0
        next_center = float(np.clip(center + step, half, width - half))
        if next_center != center + step:
            velocity = 0.0
        center = next_center
        path[i] = center
    return path, True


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
    unit = min(width // 9, (bottom - top) // 16)
    if unit < 1:
        raise RuntimeError("Video is too small to crop.")
    crop_width, crop_height = unit * 9, unit * 16
    y1 = top + ((bottom - top) - crop_height) // 2
    cuts = detect_scene_cuts(fps)

    frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    if frontal.empty() or profile.empty():
        raise RuntimeError("OpenCV's bundled frontal/profile face detectors are missing.")

    interval = max(1, round(fps / DETECTIONS_PER_SECOND))
    shot_samples = []
    current_start = 0
    samples = []
    frame_index = 0
    print("Analyzing faces in each scene...", flush=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index in cuts and frame_index > 0:
            shot_samples.append((current_start, frame_index, samples))
            current_start, samples = frame_index, []
        if (frame_index - current_start) % interval == 0:
            samples.append((frame_index, find_faces(frame, frontal, profile, top, bottom)))
        if frame_index % max(1, round(fps * 5)) == 0:
            print(f"Analyzed {frame_index / fps:.0f} seconds...", flush=True)
        frame_index += 1
    cap.release()
    if frame_index == 0:
        raise RuntimeError("No video frames decoded.")
    shot_samples.append((current_start, frame_index, samples))

    path = np.empty(frame_index, dtype=float)
    for start, end, observations in shot_samples:
        planned, detected = camera_path(start, end, observations, width, crop_width, fps)
        path[start:end] = planned
        print(f"Scene {start / fps:.2f}-{end / fps:.2f}s: "
              f"{'face tracking' if detected else 'center fallback'}", flush=True)

    print("Rendering smooth vertical video...", flush=True)
    temp = OUTPUT.with_name(OUTPUT.stem + "_partial.mp4")
    cap = cv2.VideoCapture(str(INPUT))
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
               "-r", str(fps), "-i", "pipe:0", "-i", str(INPUT),
               "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
               "-shortest", str(temp)]
    rendered = 0
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for center in path:
            ok, frame = cap.read()
            if not ok:
                break
            x1 = int(np.clip(round(center - crop_width / 2), 0, width - crop_width))
            crop = frame[y1:y1 + crop_height, x1:x1 + crop_width]
            vertical = cv2.resize(crop, (OUTPUT_WIDTH, OUTPUT_HEIGHT), interpolation=cv2.INTER_CUBIC)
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
    main()
