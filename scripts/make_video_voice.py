"""Build docs/video.mp4 from Anumit Bajpai's recorded narration over the current slides and app recording.

    python scripts/make_video_voice.py [--src "C:/path/to/recording.mp4"]

His recording (3:43, his voice over an older version of the slides) is cut into sentences using word times from a
local Whisper transcript (build/anumit_video/words.json). Pauses are tightened, two misread numbers are left out
("8.5 rejections a day"; "86%" for the OCR result, which is 68%), and section titles he read aloud are dropped.
Each sentence is placed on the slide it describes, so the video shows the current slides and app, under 3 minutes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "build" / "video"
SR = 48000
FPS = 30

# (scene, [word ranges, inclusive]); a scene is a slide PNG or "clip:<name>" (start s, length s in that recording).
SCENES = [
    ("01_title", [(0, 6), (7, 37), (38, 44)]),                                  # 45-53 ("our submission for Track 2") cut
    ("02_problem", [(54, 58), (59, 66), (75, 86), (87, 105), (106, 136)]),   # 67-74 ("8.5 rejections a day") cut
    ("02b_ocr_vs_patram", [(137, 171), (172, 189)]),
    ("03_demo_cataract", [(190, 194), (195, 203), (204, 213)]),
    ("clip:app_demo:3.5:12.3", [(214, 228), (229, 238), (239, 265)]),
    ("05_how", [(266, 269), (270, 279), (280, 302), (303, 316), (317, 325), (326, 347), (348, 367)]),
    ("06_results", [(371, 378), (379, 409), (434, 452), (461, 468)]),  # 419-433 (repeat of 70%/96%), 453-460 ("86%") cut
    ("07_failures", [(469, 486)]),
    ("08_close", [(490, 509), (510, 522)]),
]
GAP = 0.25        # silence added where words were left out
INNER = 0.26      # a silence longer than LONG inside kept speech is shortened to this
LONG = 0.40
TAIL = 0.20       # extra silence at the end of the narration
END_HOLD = 0.8


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT.parent / "1228.mp4"))
    ap.add_argument("--drop", default="", help="comma list of word ranges to leave out, e.g. 419-433 (to fit 3 min)")
    a = ap.parse_args()
    ff = ffmpeg()
    words = json.loads((ROOT / "build" / "anumit_video" / "words.json").read_text(encoding="utf-8"))
    wav = V / "voice" / "anumit_narration.wav"
    if not wav.exists():
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", a.src, "-vn", "-ac", "1", "-ar", str(SR), str(wav)],
                       check=True)
    with wave.open(str(wav)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    drop = {tuple(int(v) for v in d.split("-")) for d in a.drop.split(",") if d}
    fade = int(0.02 * SR)
    hop = SR // 100                                                   # 10 ms
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)    # loudness per 10 ms

    def quiet(lo: float, hi: float) -> float:
        """The quietest 10 ms point between lo and hi (seconds in the recording)."""
        a0, a1 = max(0, int(lo * 100)), min(len(db) - 1, max(int(lo * 100) + 1, int(hi * 100)))
        k = a0 + int(np.argmin(db[a0:a1 + 1]))
        return k / 100

    # Kept word ranges in order; consecutive ranges form one continuous span (no cut inside a span).
    kept = [(si, i, j) for si, (_, ranges) in enumerate(SCENES) for (i, j) in ranges if (i, j) not in drop]
    spans = []
    for si, i, j in kept:
        if spans and spans[-1]["j"] + 1 == i:
            spans[-1]["j"] = j
            if spans[-1]["scene"] != si:
                spans[-1]["starts"].append((si, i))
        else:
            new_scene = not spans or spans[-1]["scene"] != si
            spans.append({"i": i, "j": j, "starts": [(si, i)] if new_scene else []})
        spans[-1]["scene"] = si

    def boundary(k: int) -> float:
        """A quiet point between word k-1 and word k."""
        if k == 0:
            return quiet(max(0, words[0]["start"] - 0.4), words[0]["start"])
        return quiet(words[k - 1]["end"] - 0.08, words[k]["start"] + 0.08)

    out_parts, out_len, mapping, scene_src = [], 0, [], {}
    warn = []
    for n, sp in enumerate(spans):
        s = boundary(sp["i"])
        e = quiet(words[sp["j"]]["end"] - 0.08, words[sp["j"] + 1]["start"] + 0.08) if sp["j"] + 1 < len(words) \
            else words[sp["j"]]["end"] + 0.3
        for at in (s, e):
            if db[int(at * 100)] > -40:
                warn.append(f"cut at {at:.2f}s is not quiet ({db[int(at * 100)]:.0f} dB)")
        for si, k in sp["starts"]:
            scene_src[si] = boundary(k) if k != sp["i"] else s
        # Shorten real silences (quieter than -48 dB for over LONG s) inside the span to INNER s.
        quiet_run = db[int(s * 100):int(e * 100)] < -48
        pieces, cur, run = [], int(s * 100), None
        for f, q in enumerate(quiet_run, start=int(s * 100)):
            if q and run is None:
                run = f
            if (not q or f == int(e * 100) - 1) and run is not None:
                if (f - run) / 100 > LONG:
                    keep = int(INNER * 100 / 2)
                    pieces.append((cur, run + keep))
                    cur = f - keep
                run = None
        pieces.append((cur, int(e * 100)))
        if n:
            gap = np.zeros(int(GAP * SR), np.float32)
            out_parts.append(gap)
            out_len += len(gap)
        for p0, p1 in pieces:
            seg = x[p0 * hop:p1 * hop].copy()
            ramp = np.linspace(0, 1, min(fade, len(seg) // 2), dtype=np.float32)
            if len(ramp):
                seg[:len(ramp)] *= ramp
                seg[-len(ramp):] *= ramp[::-1]
            mapping.append((p0 / 100, p1 / 100, out_len / SR))
            out_parts.append(seg)
            out_len += len(seg)

    def to_out(t_src: float) -> float:
        for a0, a1, o in mapping:
            if a0 <= t_src <= a1:
                return o + (t_src - a0)
        return min((o for a0, _, o in mapping if a0 >= t_src), default=out_len / SR)

    total = out_len / SR + TAIL + END_HOLD
    cuts = [round(to_out(scene_src[si]) * FPS) for si in range(len(SCENES))] + [int(np.ceil(total * FPS))]
    cuts[0] = 0
    audio = [np.concatenate(out_parts), np.zeros(int(round(cuts[-1] / FPS * SR)) - out_len, np.float32)]
    plan = [(SCENES[si][0], (cuts[si + 1] - cuts[si]) / FPS, cuts[si] / FPS) for si in range(len(SCENES))]
    t = cuts[-1] / FPS
    for m in warn:
        print("note:", m)
    narration = V / "voice" / "anumit_edit.wav"
    with wave.open(str(narration), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(np.concatenate(audio), -1, 1) * 32767).astype(np.int16).tobytes())

    clips = []
    (V / "clips_voice").mkdir(parents=True, exist_ok=True)
    for scene, dur, start in plan:
        out = V / "clips_voice" / f"{scene.split(':')[1] if scene.startswith('clip:') else scene}.mp4"
        if scene.startswith("clip:"):
            _, name, ss, length = scene.split(":")
            speed = max(0.6, min(1.6, float(length) / dur))
            vf = (f"setpts=(PTS-STARTPTS)/{speed:.3f},scale=1920:1080,fps={FPS},"
                  f"tpad=stop_mode=clone:stop_duration={dur:.2f}")
            subprocess.run([ff, "-y", "-loglevel", "error", "-ss", ss, "-t", length, "-i", str(V / f"{name}.mp4"),
                            "-vf", vf, "-t", f"{dur:.3f}", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-r", str(FPS), str(out)], check=True)
        else:
            subprocess.run([ff, "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS), "-i",
                            str(V / "slides" / f"{scene}.png"), "-t", f"{dur:.3f}", "-vf", "scale=1920:1080",
                            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", str(FPS),
                            str(out)], check=True)
        clips.append(out)
        print(f"{scene:28} starts {start:6.1f} s, {dur:5.1f} s")
    lst = V / "clips_voice.txt"
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips), encoding="utf-8")
    silent = V / "video_voice_silent.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(silent)], check=True)
    out = ROOT / "docs" / "video.mp4"
    # His voice was recorded quietly (-25 LUFS): raise it to web level, with a limiter so peaks never clip.
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(narration), "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-af", "highpass=f=70,volume=10dB,alimiter=limit=0.89:level=false",
                    "-c:a", "aac", "-b:a", "160k", "-ar", str(SR), "-shortest", "-movflags", "+faststart", str(out)],
                   check=True)
    print(f"wrote {out.relative_to(ROOT)}: {t:.1f} s" + ("  ** OVER 3 MINUTES **" if t > 180 else ""))


if __name__ == "__main__":
    main()
