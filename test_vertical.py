import subprocess

print("Converting video to vertical format...")

subprocess.run([
    "ffmpeg",
    "-y",
    "-loglevel", "error",
    "-i", "input.mp4",
    "-vf",
    "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1",
    "-c:v", "libx264",
    "-preset", "fast",
    "-c:a", "aac",
    "vertical.mp4"
], check=True)

print("Vertical video completed!")
print("Saved as vertical.mp4")