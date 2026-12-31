import subprocess
import json

user_input = input("Enter your editing command: ")

prompt = f"""
You are an AI video editing command parser.

Convert the user command into JSON.

Available settings:
- duration: integer in seconds, or null
- subtitles: true or false
- subtitle_color: color name
- zoom: true or false
- style: normal or cinematic

Default settings:
- duration: null
- subtitles: false
- subtitle_color: white
- zoom: false
- style: normal

Return only valid JSON.
Do not include explanations or markdown.

User command: {user_input}
"""

result = subprocess.run(
    ["ollama", "run", "qwen3.5:4b", "--think=false", prompt],
    capture_output=True,
    text=True,
    encoding="utf-8"
)

try:
    settings = json.loads(result.stdout.strip())
    print(json.dumps(settings, indent=4))
except json.JSONDecodeError:
    print("Invalid AI response:")
    print(result.stdout)
    print(result.stderr)