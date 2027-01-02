"""Local framing correction editor and exporter for wide + vertical renders."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import queue
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path
from typing import Sequence

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ORIGINAL_ID = "6ce4726b9394354c8e05d3a1b52d5ee6c62965610f2f938599640fba12910afc"


def run(args: list[str]) -> bytes:
    """Execute a subprocess and raise RuntimeError with trailing stderr on failure."""
    result = subprocess.run(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=FLAGS
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1000:])
    return result.stdout


def probe(path: Path) -> tuple[int, int, Fraction, int]:
    """Probe width, height, frame rate fraction, and frame count using ffprobe."""
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    data = json.loads(
        run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration",
                "-of", "json", str(path),
            ]
        )
    )["streams"][0]
    rate = Fraction(data["avg_frame_rate"])
    if rate <= 0:
        raise ValueError(f"Invalid frame rate in {path}: {data.get('avg_frame_rate')!r}")
    count = data.get("nb_frames")
    n = int(count) if count and count != "N/A" else round(float(data["duration"]) * float(rate))
    if n <= 0:
        raise ValueError(f"No video frames detected in {path}.")
    return int(data["width"]), int(data["height"]), rate, n


def digest(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def legacy_preset() -> list[list]:
    """Built-in starter preset for the original sample clip only."""
    return [
        [197, 240, [[197, 599], [224, 615], [239, 933]]],
        [312, 390, [[312, 962], [342, 550], [389, 550]]],
        [390, 432, [[390, 462], [412, 462], [431, 845]]],
    ]


def center_at(points: list[list[int]], frame: int) -> float:
    """Cosine-eased horizontal center interpolation at a given frame."""
    for (a, x), (b, y) in zip(points, points[1:]):
        if frame <= b:
            return x + (y - x) * (1 - math.cos(math.pi * max(0, frame - a) / (b - a))) / 2
    return float(points[-1][1])


def expression(points: list[list[int]]) -> str:
    """Build an FFmpeg expression string representing cosine-eased keyframes."""
    value = str(points[0][1])
    for (a, x), (b, y) in zip(points, points[1:]):
        if x != y:
            value += f"+({y - x})*(1-cos(PI*clip((n-{a})/{b - a},0,1)))/2"
    return value


class Project:
    """Framing repair project pairing a wide source video with its vertical render."""

    def __init__(
        self,
        source: str | Path = "input.mp4",
        base: str | Path = "smooth_vertical_fixed.mp4",
        use_preset: bool = True,
    ) -> None:
        self.source = Path(source)
        self.base = Path(base)
        self.w, self.h, self.rate, self.count = probe(self.source)
        self.ow, self.oh, fps, n = probe(self.base)
        if abs(float(self.rate - fps)) * max(n, self.count) / float(fps) > 0.5 or n != self.count:
            raise ValueError(
                "Use the matching input and vertical render. Their frame counts or rates differ."
            )
        if self.ow >= self.oh or self.w / self.h <= self.ow / self.oh:
            raise ValueError("Choose a wide input and its vertical render.")
        self.fps = float(fps)
        self.cw = round(self.h * self.ow / self.oh)
        self.duration = n / self.fps
        key = digest(self.source)
        self.file = self.source.parent / f"framing_{key[:12]}_{digest(self.base)[:12]}.json"
        self.rows: list[list] = legacy_preset() if (use_preset and key == ORIGINAL_ID) else []
        if self.file.is_file():
            self.rows = json.loads(self.file.read_text(encoding="utf-8"))
        self.check(self.rows)

    def limit(self, x: float) -> int:
        """Clamp a horizontal crop center within valid bounds."""
        half = math.ceil(self.cw / 2)
        return int(max(half, min(self.w - half, round(x))))

    def check(self, rows: list[list]) -> None:
        """Validate non-overlapping frame ranges and monotonic crop keyframes."""
        stop = 0
        for a, b, pts in rows:
            if not (
                type(a) is type(b) is int
                and stop <= a < b <= self.count
                and pts
                and pts[0][0] == a
            ):
                raise ValueError("Choose a non-overlapping range inside the video.")
            last = a - 1
            for t, x in pts:
                if not (type(t) is type(x) is int and last < t < b and self.limit(x) == x):
                    raise ValueError("Each crop point must be inside its selection.")
                last = t
            stop = b

    def save(self, rows: list[list]) -> None:
        """Atomically persist framing corrections JSON beside the source video."""
        self.check(rows)
        temp = self.file.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        temp.replace(self.file)
        self.rows = rows

    def output_name(self, explicit_output: str | Path | None = None) -> Path:
        """Return explicit output path or generate a non-colliding repaired filename."""
        if explicit_output is not None:
            return Path(explicit_output)
        dest = self.base.with_name("smooth_vertical_repaired.mp4")
        k = 2
        while dest.exists():
            dest = self.base.with_name(f"smooth_vertical_repaired_{k}.mp4")
            k += 1
        return dest

    def graph(self) -> str:
        """Build the FFmpeg filtergraph overlaying repaired ranges onto the base render."""
        self.check(self.rows)
        if not self.rows:
            raise ValueError("Add at least one correction before exporting.")
        select = "+".join(f"between(n,{a},{b - 1})" for a, b, _ in self.rows)
        cx = "+".join(f"between(n,{a},{b - 1})*({expression(p)})" for a, b, p in self.rows)
        sample = f"round(t*{self.rate.numerator}/{self.rate.denominator})"
        active = select.replace("(n,", f"({sample},")
        clock = f"N*{self.rate.denominator}/({self.rate.numerator}*TB)"
        return (
            f"[0:v]settb=AVTB,setpts={clock}[old];"
            f"[1:v]settb=AVTB,setpts={clock},"
            f"crop={self.cw}:{self.h}:x='round(({cx})-{self.cw / 2})':y=0:exact=1,"
            f"select='({select})+not(mod(n,12))',"
            f"scale={self.ow}:{self.oh}:flags=lanczos,setsar=1,format=yuv420p[new];"
            f"[old][new]overlay=enable='{active}':eof_action=pass:format=yuv420,setsar=1[out]"
        )

    def render(self, dest: Path) -> Path:
        """Render the repaired MP4 using portable -filter_complex_script."""
        graph = self.graph()
        if dest.exists():
            raise FileExistsError("Output already exists. Choose a new name or export again.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            code = Path(tmp) / "filter.txt"
            code.write_text(graph, encoding="ascii")
            part = Path(tmp) / "render.mp4"
            run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "3",
                    "-i", str(self.base), "-i", str(self.source),
                    "-filter_complex_script", str(code),
                    "-map", "[out]", "-map", "0:a?", "-c:a", "copy", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-threads", "5",
                    "-r", str(self.rate), "-movflags", "+faststart", str(part),
                ]
            )
            w, h, rate, count = probe(part)
            if (w, h, count) != (self.ow, self.oh, self.count) or abs(float(rate) - self.fps) > 0.001:
                raise ValueError(
                    "Frame count or size changed. Check that both videos use a constant frame rate."
                )
            if dest.exists():
                raise FileExistsError("Output name is taken. Export again.")
            part.rename(dest)
        return dest


def still(p: Project, frame: int, w: int, h: int) -> bytes:
    """Decode a single PPM preview frame from the source video."""
    sec = max(0.0, (frame - 0.2) / p.fps)
    return run(
        [
            "ffmpeg", "-v", "error", "-ss", f"{sec:.8f}", "-i", str(p.source),
            "-frames:v", "1", "-vf", f"scale={w}:{h}", "-c:v", "ppm",
            "-f", "image2pipe", "pipe:1",
        ]
    )


def region(p: Project, start: str | float, end: str | float) -> tuple[int, int]:
    """Convert start/end seconds to half-open frame indices [i, j)."""
    a, b = float(start), float(end)
    if not (0 <= a < b <= p.duration + 0.00051):
        raise ValueError("Start and end must be in seconds, within the clip.")
    i, j = [min(p.count, math.ceil(t * p.fps - 1e-6)) for t in (a, b)]
    if i >= j:
        raise ValueError("Select at least one frame.")
    return i, j


def edit_point(pts: list[list[int]], start: int, frame: int, x: int, hold: bool = False) -> list[list[int]]:
    """Insert or update a crop keyframe within a range."""
    if hold or not pts:
        return [[start, x]]
    anchors = dict(pts)
    anchors[frame] = x
    return [[t, v] for t, v in sorted(anchors.items())]


def editor(p: Project, explicit_output: str | Path | None = None) -> None:
    """Launch the Tkinter interactive framing repair GUI."""
    import tkinter as tk
    from copy import deepcopy
    from tkinter import messagebox

    win = tk.Tk()
    win.tk.call("tk", "scaling", min(1.45, float(win.tk.call("tk", "scaling"))))
    win.title("Framing corrections   /   " + p.source.name)
    bg, card, ink, muted, teal, blue = "#10141d", "#212a39", "#f3f6fa", "#b6c2d5", "#55e2bf", "#89baff"
    win.configure(bg=bg)
    win.option_add("*Font", "{Segoe UI} 10")

    def row(parent):
        box = tk.Frame(parent, bg=bg)
        box.pack(fill="x", pady=4)
        return box

    def label(parent, t="", c=ink, **kw):
        item = tk.Label(parent, text=t, fg=c, bg=bg, **kw)
        item.pack(side="left", padx=3)
        return item

    def button(parent, t, action, bright=False):
        b = tk.Button(
            parent, text=t, command=action, relief="flat", bd=0, padx=10, pady=6,
            bg=teal if bright else card, fg=bg if bright else ink,
            activebackground=blue, activeforeground=bg, cursor="hand2",
        )
        b.pack(side="left", padx=3)
        return b

    box = tk.Frame(win, bg=bg, padx=16, pady=10)
    box.pack(fill="both", expand=True)
    top = row(box)
    label(top, "Framing corrections", font=("Segoe UI", 15, "bold"))
    label(top, f"{p.duration:.2f} seconds   /   {p.ow} × {p.oh}", muted)
    label(row(box), "Drag across the timeline to select a new range, or choose a saved range on the right.", muted)
    timeline = tk.Canvas(box, height=51, bg=card, highlightthickness=0, cursor="crosshair")
    timeline.pack(fill="x")
    mid = row(box)
    left = tk.Frame(mid, bg=bg)
    left.pack(side="left", anchor="n", padx=(0, 14))
    side = tk.Frame(mid, bg=bg)
    side.pack(side="left", anchor="n", fill="both", expand=True)
    H = min(344, max(180, win.winfo_screenheight() - 465))
    W = min(620, max(200, win.winfo_screenwidth() - 460), round(H * p.w / p.h))
    H = round(W * p.h / p.w)
    pic = tk.Canvas(left, width=W, height=H, bg="#000000", highlightthickness=0, cursor="crosshair")
    pic.pack()
    label(row(left), "Click the picture to place the crop. Scrub and click again to pan.", muted)
    ruler = tk.Canvas(left, width=W, height=30, bg=card, highlightthickness=0, cursor="hand2")
    ruler.pack()
    controls = row(left)
    label(row(side), "Saved ranges", font=("Segoe UI", 11, "bold"))
    listing = tk.Listbox(
        side, width=32, height=5, exportselection=False, bg=card, fg=ink,
        selectbackground=teal, selectforeground=bg, relief="flat",
        highlightthickness=0, activestyle="none",
    )
    listing.pack(fill="x", padx=3)
    times = row(side)
    fields = []
    for name in ("Start", "End"):
        label(times, name, muted)
        e = tk.Entry(times, bg=card, fg=ink, insertbackground=ink, width=10, relief="flat")
        e.pack(side="left", ipady=4)
        fields.append(e)
    actions = row(side)
    points = row(side)
    change = row(side)
    label(row(side), "Times in seconds. Gold dots mark crop positions.", muted, font=("Segoe UI", 9))
    foot = row(box)
    status = label(foot, "", teal)
    state: dict = dict(sel=None, a=0, b=1, n=0, pts=[], job=None, dirty=False, busy=False)
    history: list[list[list]] = []

    def note(s):
        status.config(text=s)

    def draw():
        a, b, n, pts = (state[k] for k in ("a", "b", "n", "pts"))
        timeline.delete("all")
        tw = max(timeline.winfo_width(), 2)
        for start, end, _ in p.rows:
            timeline.create_rectangle(tw * start / p.count, 6, tw * end / p.count, 26, fill="#286b69", outline="")
        timeline.create_rectangle(tw * a / p.count, 5, tw * b / p.count, 27, fill=teal, outline="")
        timeline.create_line(tw * n / p.count, 0, tw * n / p.count, 30, fill="white", width=2)
        for j in range(11):
            timeline.create_text(
                3 + (tw - 6) * j / 10, 39, text=f"{p.duration * j / 10:.1f}", fill=muted,
                anchor="w" if j == 0 else "e" if j == 10 else "center",
            )
        ruler.delete("all")

        def rx(i):
            return 7 + (W - 14) * (i - a) / max(1, b - a - 1)

        ruler.create_line(7, 15, W - 7, 15, fill="#6a778e", width=2)
        for t, _x in pts:
            ruler.create_oval(rx(t) - 4, 11, rx(t) + 4, 19, fill="#ffbc62", outline="")
        ruler.create_line(rx(n), 2, rx(n), 28, fill=teal, width=2)
        clock.config(text=f"{n / p.fps:.3f} s")
        pic.delete("guide")
        x = center_at(pts, n) if pts else p.w / 2
        x0, x1 = [W * (x + d * p.cw / 2) / p.w for d in (-1, 1)]
        pic.create_rectangle(x0, 1, x1, H - 1, outline=teal, width=2, tags="guide")
        pic.create_line((x0 + x1) / 2, H / 2 - 8, (x0 + x1) / 2, H / 2 + 8, fill=teal, tags="guide")
        pic.create_line((x0 + x1) / 2 - 8, H / 2, (x0 + x1) / 2 + 8, H / 2, fill=teal, tags="guide")

    def image():
        state["job"] = None
        try:
            pic.img = tk.PhotoImage(data=still(p, state["n"], W, H), format="ppm")
            pic.delete("picture")
            pic.create_image(0, 0, image=pic.img, anchor="nw", tags="picture")
            pic.tag_lower("picture")
        except Exception as e:
            note(str(e)[:90])

    def seek(n):
        state["n"] = max(state["a"], min(state["b"] - 1, n))
        draw()
        if state["job"] is not None:
            win.after_cancel(state["job"])
        state["job"] = win.after(55, image)

    def update_fields():
        for entry, i in zip(fields, (state["a"], state["b"])):
            entry.delete(0, "end")
            entry.insert(0, f"{i / p.fps:.6f}".rstrip("0").rstrip("."))
        state["times"] = [e.get() for e in fields]

    def discard():
        return not state["dirty"] or messagebox.askyesno("Discard changes?", "Discard your unsaved crop positions?")

    def choose(i):
        listing.selection_clear(0, "end")
        if i is None:
            a, b, pts = 0, min(round(3 * p.fps), p.count), []
        else:
            a, b, pts = deepcopy(p.rows[i])
            listing.selection_set(i)
            listing.see(i)
        state.update(sel=i, a=a, b=b, pts=pts, dirty=False)
        update_fields()
        seek(a)
        note("Saved ranges are ready to export." if p.rows else "Select a range, then click a subject.")

    def on_list(_event):
        ids = listing.curselection()
        if not ids or ids[0] == state["sel"]:
            return
        if discard():
            choose(ids[0])
        else:
            listing.selection_clear(0, "end")
            if state["sel"] is not None:
                listing.selection_set(state["sel"])

    def refresh(i):
        listing.delete(0, "end")
        for a, b, pts in p.rows:
            motion = "Hold" if len(pts) == 1 else "Pan"
            listing.insert("end", f"  {a / p.fps:.3f} – {b / p.fps:.3f} s    ·    {motion}")
        choose(i)

    def new(a, b):
        state.update(sel=None, a=a, b=b, pts=[], dirty=False)
        listing.selection_clear(0, "end")
        update_fields()
        seek(a)
        note("Click your subject in the picture, then save the range.")

    def from_fields():
        try:
            a, b = region(p, *[e.get() for e in fields])
            if discard():
                new(a, b)
        except ValueError as ex:
            messagebox.showerror("Check the time range", str(ex))

    def frame_for(event):
        return min(p.count - 1, max(0, int(event.x * p.count / timeline.winfo_width())))

    def start_drag(event):
        state["drag"] = frame_for(event) if discard() else None
        move_drag(event)

    def move_drag(event):
        first = state.get("drag")
        if first is not None:
            a, b = sorted([first, frame_for(event)])
            new(a, b + 1)

    def scrub(event):
        seek(round(state["a"] + (event.x - 7) / (W - 14) * (state["b"] - 1 - state["a"])))

    def mark(event):
        if state["job"] is not None:
            win.after_cancel(state["job"])
            image()
        x = p.limit(event.x * p.w / W)
        state["pts"] = edit_point(state["pts"], state["a"], state["n"], x)
        state["dirty"] = True
        note("Crop changed. Save the range before exporting.")
        draw()

    def hold():
        x = p.limit(center_at(state["pts"], state["n"])) if state["pts"] else p.w // 2
        state["pts"] = [[state["a"], x]]
        state["dirty"] = True
        draw()
        note("The crop will hold here for this range. Click Save range.")

    def commit(rows, idx):
        if state["busy"]:
            return
        try:
            old = p.rows
            p.save(rows)
            history.append(old)
            refresh(idx)
        except Exception as ex:
            messagebox.showerror("Could not save", str(ex))

    def save():
        if [e.get() for e in fields] != state["times"]:
            return note("Click New range to use the times you typed, then place the crop.")
        if not state["pts"]:
            return note("Click the picture to choose a subject first.")
        rowdata = [state["a"], state["b"], deepcopy(state["pts"])]
        rows = [r for j, r in enumerate(p.rows) if j != state["sel"]] + [rowdata]
        rows.sort()
        commit(rows, rows.index(rowdata))

    def remove():
        i = state["sel"]
        if i is not None and discard():
            rows = p.rows[:i] + p.rows[i + 1 :]
            commit(rows, 0 if rows else None)

    def undo():
        if not history or state["busy"] or not discard():
            return
        rows = history.pop()
        p.save(rows)
        refresh(0 if rows else None)

    results: queue.Queue[tuple[bool, str]] = queue.Queue()

    def poll():
        if results.empty():
            win.after(200, poll)
            return
        state["busy"] = False
        export_btn.configure(state="normal", text="Export MP4")
        ok, msg = results.get()
        note("Saved " + msg if ok else "Export failed.")
        if ok:
            messagebox.showinfo("Video saved", "In your project folder\n" + msg)
        else:
            messagebox.showerror("Export failed", msg)

    def export():
        if state["busy"]:
            return
        if state["dirty"] or [e.get() for e in fields] != state["times"] or state["sel"] is None:
            return note("Save your new range or select a saved one before exporting.")
        dest = p.output_name(explicit_output)
        state["busy"] = True
        export_btn.configure(state="disabled", text="Rendering…")
        note("Rendering saved ranges. Keep this window open.")

        def work():
            try:
                p.render(dest)
                results.put((True, dest.name))
            except Exception as e:
                results.put((False, str(e)))

        threading.Thread(target=work, daemon=False).start()
        poll()

    def quit_editor():
        if state["busy"]:
            return note("Wait for the export to finish.")
        if discard():
            win.destroy()

    button(controls, "‹ Frame", lambda: seek(state["n"] - 1))
    clock = label(controls, "", teal, width=11)
    button(controls, "Frame ›", lambda: seek(state["n"] + 1))
    button(actions, "New range", from_fields)
    button(actions, "Hold here", hold)
    button(points, "Save range", save, True)
    button(points, "Remove range", remove)
    button(change, "Undo save", undo)
    export_btn = button(change, "Export MP4", export, True)
    pic.bind("<Button-1>", mark)
    timeline.bind("<Button-1>", start_drag)
    timeline.bind("<B1-Motion>", move_drag)
    timeline.bind("<Configure>", lambda _ev: draw())
    ruler.bind("<Button-1>", scrub)
    ruler.bind("<B1-Motion>", scrub)
    listing.bind("<<ListboxSelect>>", on_list)
    win.protocol("WM_DELETE_WINDOW", quit_editor)
    refresh(0 if p.rows else None)
    win.mainloop()


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the framing correction tool."""
    parser = argparse.ArgumentParser(
        prog="fix_ranges",
        description="Interactively adjust and export framing corrections between wide and vertical videos.",
    )
    parser.add_argument(
        "--source",
        default="input.mp4",
        help="Path to the original wide source video (default: input.mp4).",
    )
    parser.add_argument(
        "--base",
        default="smooth_vertical_fixed.mp4",
        help="Path to the reframed vertical base video (default: smooth_vertical_fixed.mp4).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional explicit output MP4 path.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Headlessly export saved framing ranges without opening the GUI.",
    )
    parser.add_argument(
        "--no-preset",
        action="store_true",
        help="Ignore the legacy built-in sample clip preset.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI/GUI entrypoint for framing corrections."""
    args = build_arg_parser().parse_args(argv)
    try:
        print("Opening matched videos...", flush=True)
        project = Project(
            source=args.source,
            base=args.base,
            use_preset=not args.no_preset,
        )
        if args.export:
            print("Rendering saved ranges...", flush=True)
            dest = project.render(project.output_name(args.output))
            print("Saved", dest)
        else:
            editor(project, explicit_output=args.output)
    except Exception as exc:
        print("Could not continue.", exc, file=sys.stderr)
        return 1
    return 0
