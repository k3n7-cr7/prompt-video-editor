
import cv2
import subprocess
import numpy as np
import math
import os

# CAMERA SETTINGS

DEAD_ZONE = 0.14
CAMERA_SPEED = 0.40
CAMERA_SMOOTHNESS = 0.55
DETECTIONS_PER_SECOND = 5

# LOAD FACE DETECTOR

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if detector.empty():
    raise RuntimeError("Could not load face detector.")

cap = cv2.VideoCapture("input.mp4")

if not cap.isOpened():
    raise RuntimeError("Could not open input.mp4.")

fps = cap.get(cv2.CAP_PROP_FPS)

if not math.isfinite(fps) or fps <= 0:
    fps = 30

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

unit = min(width // 9, height // 16)

if unit < 1:
    raise RuntimeError("Invalid video dimensions.")

crop_width = unit * 9
crop_height = unit * 16

output_width = 720
output_height = 1280

interval = max(
    1, round(fps / DETECTIONS_PER_SECOND)
)

sample_frames = []
sample_positions = []

target_x = None
last_seen = -999999
frame_number = 0
face_detections = 0

# PASS 1: ANALYZE SUBJECT MOVEMENT

print("Analyzing subject movement...")

while True:
    success, frame = cap.read()

    if not success:
        break

    if frame_number % interval == 0:

        scale = min(1.0, 640 / width)

        small_frame = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale
        )

        gray = cv2.cvtColor(
            small_frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(25, 25)
        )

        if len(faces) > 0:

            candidates = [
                ((x + w / 2) / scale, w * h)
                for x, y, w, h in faces
            ]

            selected = None

            if target_x is None:
                selected = max(
                    candidates,
                    key=lambda face: face[1]
                )

            else:
                nearest = min(
                    candidates,
                    key=lambda face: abs(
                        face[0] - target_x
                    )
                )

                if abs(nearest[0] - target_x) < width * 0.25:
                    selected = nearest

                elif frame_number - last_seen > fps * 2:
                    selected = max(
                        candidates,
                        key=lambda face: face[1]
                    )

            if selected is not None:
                target_x = selected[0]
                last_seen = frame_number
                face_detections += 1

        if target_x is not None:
            sample_frames.append(frame_number)
            sample_positions.append(target_x)

    frame_number += 1

cap.release()

if frame_number == 0:
    raise RuntimeError("No video frames found.")

total_frames = frame_number

if not sample_positions:
    sample_frames = [0]
    sample_positions = [width / 2]

# SMOOTH CAMERA PATH

print("Smoothing camera movement...")

smoothed_positions = []

for i in range(len(sample_positions)):
    start = max(0, i - 2)
    end = min(len(sample_positions), i + 3)

    smoothed_positions.append(
        float(np.median(
            sample_positions[start:end]
        ))
    )

camera_path = np.interp(
    np.arange(total_frames),
    sample_frames,
    smoothed_positions
)

# PASS 2: RENDER VIDEO

cap = cv2.VideoCapture("input.mp4")

writer = cv2.VideoWriter(
    "smooth_temp.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (output_width, output_height)
)

if not cap.isOpened() or not writer.isOpened():
    cap.release()
    writer.release()
    raise RuntimeError("Could not start rendering.")

min_center = crop_width / 2
max_center = width - crop_width / 2

center_x = float(np.clip(
    camera_path[0],
    min_center,
    max_center
))

velocity = 0
dead_zone = crop_width * DEAD_ZONE
max_speed = crop_width * CAMERA_SPEED

frame_number = 0

print("Rendering smooth cinematic reframing...")

while True:
    success, frame = cap.read()

    if not success:
        break

    desired_x = camera_path[
        min(frame_number, total_frames - 1)
    ]

    desired_x = float(np.clip(
        desired_x,
        min_center,
        max_center
    ))

    error = desired_x - center_x

    # Ignore minor head movements

    if abs(error) < dead_zone:
        desired_velocity = 0

    else:
        remaining = abs(error) - dead_zone

        desired_velocity = (
            math.copysign(1, error) *
            min(max_speed, remaining / 0.4)
        )

    # Smooth acceleration and deceleration

    alpha = 1 - math.exp(
        -1 / (fps * CAMERA_SMOOTHNESS)
    )

    velocity += alpha * (
        desired_velocity - velocity
    )

    center_x += velocity / fps

    center_x = float(np.clip(
        center_x,
        min_center,
        max_center
    ))

    left = int(center_x - crop_width / 2)

    left = max(
        0, min(left, width - crop_width)
    )

    top = (height - crop_height) // 2

    cropped = frame[
        top:top + crop_height,
        left:left + crop_width
    ]

    resized = cv2.resize(
        cropped,
        (output_width, output_height)
    )

    writer.write(resized)

    frame_number += 1

cap.release()
writer.release()

# RESTORE AUDIO AND EXPORT

print("Restoring original audio...")

subprocess.run([
    "ffmpeg", "-y",
    "-loglevel", "error",
    "-i", "smooth_temp.mp4",
    "-i", "input.mp4",
    "-map", "0:v:0",
    "-map", "1:a:0?",
    "-c:v", "libx264",
    "-preset", "fast",
    "-crf", "18",
    "-pix_fmt", "yuv420p",
    "-c:a", "aac",
    "-shortest",
    "smooth_vertical.mp4"
], check=True)

os.remove("smooth_temp.mp4")

print("\nSmooth reframing completed!")
print("Face detections:", face_detections)
print("Saved as smooth_vertical.mp4")
