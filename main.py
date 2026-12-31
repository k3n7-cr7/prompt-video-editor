
import whisper
import subprocess
import json
from remove_silence import remove_silence

# 1. Understand user instructions

user_input = input("How do you want to edit your video? ")

prompt = f"""
You are an AI video editing command parser.

Convert the user's instruction into valid JSON.

Available settings:
- duration: positive integer or null
- subtitles: true or false
- subtitle_color: yellow, white, red, green, blue or pink
- remove_silence: true or false
- aspect_ratio: original, 9:16, 1:1 or 16:9

Default settings:
- duration: null
- subtitles: true
- subtitle_color: yellow
- remove_silence: false
- aspect_ratio: original

Rules:
- Remove pauses or dead air: remove_silence is true.
- Vertical, Instagram Reels, TikTok or YouTube Shorts: 9:16.
- Square video: 1:1.
- Horizontal or landscape video: 16:9.

Return only valid JSON.
Do not include markdown or explanations.

User instruction: {user_input}
"""

print("Understanding your instructions...")

response = subprocess.run(
    ["ollama", "run", "qwen3.5:4b", "--think=false", prompt],
    capture_output=True,
    text=True,
    encoding="utf-8"
)

if response.returncode != 0:
    print("Ollama error:", response.stderr)
    exit()

try:
    settings = json.loads(response.stdout.strip())
except json.JSONDecodeError:
    print("Invalid AI response:", response.stdout)
    exit()

if not isinstance(settings, dict):
    print("Invalid editing settings.")
    exit()

print("\nEditing settings:")
print(json.dumps(settings, indent=4))

duration = settings.get("duration")
subtitles = settings.get("subtitles", True)
subtitle_color = settings.get("subtitle_color", "yellow")
remove_pauses = settings.get("remove_silence", False)
aspect_ratio = settings.get("aspect_ratio", "original")

if duration is not None and (
    type(duration) is not int or duration <= 0
):
    print("Invalid duration.")
    exit()

if type(subtitles) is not bool or type(remove_pauses) is not bool:
    print("Invalid editing settings.")
    exit()

# 2. Remove silence

video_file = "input.mp4"

if remove_pauses:
    print("\nRemoving awkward pauses...")
    video_file = remove_silence()

# 3. Video aspect ratio

resolutions = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080)
}

filters = []

width, height = 1080, 1920

if aspect_ratio in resolutions:
    width, height = resolutions[aspect_ratio]

    filters.append(
        f"scale={width}:{height}:"
        "force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1"
    )

    print(f"Converting video to {aspect_ratio}...")

# 4. Subtitle colors

colors = {
    "yellow": "&H0000FFFF",
    "white": "&H00FFFFFF",
    "red": "&H000000FF",
    "green": "&H0000FF00",
    "blue": "&H00FF0000",
    "pink": "&H00CBC0FF"
}

selected_color = colors.get(
    subtitle_color, colors["yellow"]
)

# 5. Animated subtitles

def timestamp(seconds):
    cs = round(seconds * 100)
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


if subtitles:
    print("\nLoading Whisper model...")
    model = whisper.load_model("base")

    print("Transcribing video...")

    result = model.transcribe(
        video_file,
        word_timestamps=True
    )

    font_size = round(height * 0.052)
    margin = round(height * 0.094)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{font_size},{selected_color},&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,2,2,30,30,{margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    with open("animated.ass", "w", encoding="utf-8") as f:
        f.write(header)

        for segment in result["segments"]:
            for word in segment.get("words", []):

                if duration and word["start"] >= duration:
                    continue

                start = timestamp(word["start"])
                end_time = word["end"]

                if duration:
                    end_time = min(end_time, duration)

                end = timestamp(end_time)

                if start == end:
                    continue

                text = word["word"].strip().upper()

                animation = (
                    r"{\fscx75\fscy75"
                    r"\t(0,100,\fscx115\fscy115)"
                    r"\t(100,180,\fscx100\fscy100)}"
                )

                f.write(
                    f"Dialogue: 0,{start},{end},Default,,0,0,0,,"
                    f"{animation}{text}\n"
                )

    filters.append("ass=animated.ass")

    print("Animated captions generated!")

# 6. Build FFmpeg command

command = [
    "ffmpeg",
    "-y",
    "-loglevel", "error",
    "-i", video_file
]

if duration:
    command.extend(["-t", str(duration)])

if filters:
    command.extend(["-vf", ",".join(filters)])

command.extend([
    "-c:v", "libx264",
    "-preset", "fast",
    "-c:a", "aac",
    "-movflags", "+faststart",
    "output.mp4"
])

# 7. Export video

print("\nRendering your video...")

subprocess.run(command, check=True)

print("\nAI video editing completed!")
print("Saved as output.mp4")
