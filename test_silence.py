import subprocess
import re

print("Analyzing video for silence...")

result = subprocess.run(
    [
        "ffmpeg",
        "-i", "input.mp4",
        "-af", "silencedetect=noise=-25dB:d=0.3",
        "-vn",
        "-f", "null",
        "-"
    ],
    capture_output=True,
    text=True
)

if result.returncode != 0:
    print("FFmpeg error:")
    print(result.stderr)
    exit()

starts = re.findall(
    r"silence_start: ([\d.]+)",
    result.stderr
)

ends = re.findall(
    r"silence_end: ([\d.]+)",
    result.stderr
)

print("\nDetected silent sections:")

for start, end in zip(starts, ends):
    duration = float(end) - float(start)

    print(
        f"Start: {start}s | "
        f"End: {end}s | "
        f"Duration: {duration:.2f}s"
    )

print("\nTotal silent sections:", len(starts))