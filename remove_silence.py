
import subprocess
import re


def remove_silence():
    print("Detecting silent sections...")

    result = subprocess.run([
        "ffmpeg",
        "-i", "input.mp4",
        "-af", "silencedetect=noise=-25dB:d=0.3",
        "-vn",
        "-f", "null",
        "-"
    ], capture_output=True, text=True, check=True)

    probe = subprocess.run([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        "input.mp4"
    ], capture_output=True, text=True, check=True)

    total_duration = float(probe.stdout.strip())

    starts = re.findall(
        r"silence_start: ([\d.]+)", result.stderr
    )

    ends = re.findall(
        r"silence_end: ([\d.]+)", result.stderr
    )

    starts = [float(x) for x in starts]
    ends = [float(x) for x in ends]

    if len(starts) > len(ends):
        ends.append(total_duration)

    padding = 0.10
    keep = []
    current = 0

    for start, end in zip(starts, ends):
        cut_start = min(start + padding, total_duration)
        cut_end = max(end - padding, cut_start)

        if cut_start > current:
            keep.append((current, cut_start))

        current = max(current, cut_end)

    if current < total_duration:
        keep.append((current, total_duration))

    if not keep:
        raise RuntimeError("No usable footage found.")

    filters = []
    concat_inputs = []

    for i, (start, end) in enumerate(keep):
        filters.append(
            f"[0:v]trim=start={start}:end={end},"
            f"setpts=PTS-STARTPTS[v{i}]"
        )

        filters.append(
            f"[0:a]atrim=start={start}:end={end},"
            f"asetpts=PTS-STARTPTS[a{i}]"
        )

        concat_inputs.append(f"[v{i}][a{i}]")

    filters.append(
        "".join(concat_inputs) +
        f"concat=n={len(keep)}:v=1:a=1[outv][outa]"
    )

    print("Removing silent sections...")

    subprocess.run([
        "ffmpeg", "-y",
        "-loglevel", "error",
        "-i", "input.mp4",
        "-filter_complex", ";".join(filters),
        "-map", "[outv]",
        "-map", "[outa]",
        "-c:v", "libx264",
        "-preset", "fast",
        "-c:a", "aac",
        "no_silence.mp4"
    ], check=True)

    new_duration = sum(end - start for start, end in keep)

    print("\nEditing completed!")
    print(f"Silent sections detected: {len(starts)}")
    print(f"Original duration: {total_duration:.2f}s")
    print(f"Edited duration: {new_duration:.2f}s")
    print(f"Time removed: {total_duration-new_duration:.2f}s")
    print("Saved as no_silence.mp4")

    return "no_silence.mp4"


if __name__ == "__main__":
    remove_silence()
