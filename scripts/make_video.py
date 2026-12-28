"""Build the fallback video with synthetic narration (edge-tts): slides + app clip -> build/video/video_tts.mp4
(docs/video.mp4 is Anumit's own narration, built by scripts/make_video_voice.py)

    python scripts/make_video.py
Narration numbers are read from results/headline.json, like the slides. Voices: en-IN-PrabhatNeural (narrator),
hi-IN-SwaraNeural (the Hindi question). Replace with your own recorded voice by putting an mp3 with the same
scene name in build/video/voice/ (it is used instead of the generated one).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "build" / "video"
EDGE = str(Path(sys.executable).parent / ("edge-tts.exe" if sys.platform == "win32" else "edge-tts"))


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def scenes(h: dict) -> list[tuple[str, list[tuple[str, str]]]]:
    """(slide, [(voice, text), ...]) in order."""
    N = "en-IN-PrabhatNeural"
    H = "hi-IN-SwaraNeural"
    return [
        ("01_title", [(N, "Kaha Likha Hai. Where is it written? Ask your health insurance policy a question, in Hindi "
                          "or English, and get the answer with the page it is written on.")]),
        ("02_problem", [(N, "Last year, Indian insurers rejected twenty nine and a half lakh health claims, about eight "
                            "thousand five hundred a day. Waiting periods and exclusions are among the top reasons, "
                            "written somewhere in sixty pages of English. Many families have only the printed copy, so "
                            "the real input is a phone photo.")]),
        ("02b_ocr_vs_patram", [(N, f"On a phone photo, classic OCR runs the words together and keeps only "
                                   f"{h['ocr_nums_photo_sample']} of the numbers. Patram 1.5 reads the same photo cleanly, "
                                   f"keeping {h['md_nums_photo']}.")]),
        ("03_demo_cataract", [(H, "मोतियाबिंद के ऑपरेशन के लिए कितना कवर मिलता है?"),
                              (N, "This is a live run on a fresh Kaggle account. Patram read every page as an image, "
                                  "the Hindi question found page eight, and the answer comes back in Hindi: twenty five "
                                  "percent of the sum insured, or forty thousand rupees, per eye, with the quote checked "
                                  "on the page.")]),
        ("04_demo_notfound", [(N, "And when the policy does not say something, like the premium for a forty year old, it "
                                  "says so, instead of guessing. That is Patram's abstention, and we measure it.")]),
        ("clip:app_demo", [(N, "Here is the app. The Hindi question shows the answer with the clause boxed on the page. "
                               "Ask for the premium, which the policy never states, and it says: not written in this "
                               "policy, instead of guessing.")]),
        ("05_how", [(N, "Four steps. Patram turns each page, a PDF or a photo, into a card of clauses and limits, using an "
                        "OCR 3.0 prompt. Search combines keywords with BharatGen's Param 2 embeddings, across "
                        "languages. Patram reads the top three page images and must quote the page, or answer not "
                        "found. The answer goes back to Hindi with every number kept exactly as printed.")]),
        ("06_results", [(N, f"We tested on two hundred and eighty one pages from seven real policies, each also as a "
                            f"phone photo, with seventy seven questions in Hindi and English, and on the public "
                            f"MMLongBench Doc benchmark. On photos, classic OCR keeps {h['ocr_nums_photo_sample']} of "
                            f"the numbers on a page. Patram keeps {h['md_nums_photo']}. "
                            f"{'Given the same pages' if h['photo_comparison'] == 'same 3 pages' else 'On photos'}, Patram "
                            f"reading the image answers {h['img_photo_correct']} correctly, against "
                            f"{h['ocr_photo_correct']} from OCR text. Every number comes from one script you can "
                            f"rerun.")]),
        ("07_failures", [(N, "It still fails. The failures are listed in the write up, with the pages.")]),
        ("08_close", [(N, "Insurers, TPAs and hospital desks can run it on their own servers, so policyholder data stays "
                          "in India. Built for Bharat, on BharatGen.")]),
    ]


def tts(voice: str, text: str, dst: Path) -> None:
    import time

    for attempt in range(4):
        r = subprocess.run([EDGE, "--voice", voice, "--rate=+4%", "--text", text, "--write-media", str(dst)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000:
            return
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"edge-tts failed for {dst.name}: {(r.stderr or r.stdout)[-400:]}")


def duration(path: Path) -> float:
    r = subprocess.run([ffmpeg(), "-i", str(path)], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            hh, mm, ss = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
    return 0.0


def main() -> None:
    h = json.loads((ROOT / "results" / "headline.json").read_text(encoding="utf-8"))
    (V / "voice").mkdir(parents=True, exist_ok=True)
    (V / "clips").mkdir(parents=True, exist_ok=True)
    ff = ffmpeg()
    clips, total = [], 0.0
    skip = {"04_demo_notfound"}          # the app recording shows the "not found" case instead
    for slide, lines in scenes(h):
        if slide in skip:
            continue
        is_clip = slide.startswith("clip:")
        name = slide.split(":", 1)[1] if is_clip else slide
        png = V / "slides" / f"{slide}.png"
        src_video = V / f"{name}.mp4"
        if (is_clip and not src_video.exists()) or (not is_clip and not png.exists()):
            print("skip (no source):", slide)
            continue
        slide = name
        own = V / "voice" / f"{slide}.mp3"
        parts = []
        if own.exists() and own.stat().st_mtime > 0 and own.with_suffix(".own").exists():
            parts = [own]
        else:
            for i, (voice, text) in enumerate(lines):
                p = V / "voice" / f"{slide}_{i}.mp3"
                own_line = V / "voice" / f"{slide}_{i}_own.mp3"   # a person's recording of this one line
                if own_line.exists():
                    parts.append(own_line)
                    continue
                tts(voice, text, p)
                parts.append(p)
        lst = V / "voice" / f"{slide}.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        audio = V / "voice" / f"{slide}_all.mp3"
        subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(audio)],
                       check=True, capture_output=True)
        d = duration(audio) + 0.6
        total += d
        clip = V / "clips" / f"{slide}.mp4"
        if is_clip:
            speed = max(0.6, min(1.6, duration(src_video) / d))     # fit the recording to the narration
            subprocess.run([ff, "-y", "-i", str(src_video), "-i", str(audio), "-filter_complex",
                            f"[0:v]setpts=PTS/{speed:.3f},scale=1920:1080,fps=25,tpad=stop_mode=clone:stop_duration=5[v]",
                            "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                            "-b:a", "160k", "-t", f"{d:.2f}", str(clip)], check=True, capture_output=True)
            clips.append(clip)
            print(f"{slide:22} {d:5.1f}s  (total {total:5.1f}s)  [screen recording x{speed:.2f}]")
            continue
        subprocess.run([ff, "-y", "-loop", "1", "-framerate", "25", "-i", str(png), "-i", str(audio),
                        "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-vf", "scale=1920:1080",
                        "-c:a", "aac", "-b:a", "160k", "-t", f"{d:.2f}", "-shortest", str(clip)],
                       check=True, capture_output=True)
        clips.append(clip)
        print(f"{slide:22} {d:5.1f}s  (total {total:5.1f}s)")
    lst = V / "clips.txt"
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips), encoding="utf-8")
    out = ROOT / "build" / "video" / "video_tts.mp4"
    subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)],
                   check=True, capture_output=True)
    print(f"wrote {out.relative_to(ROOT)}: {total:.0f} s" + ("  ** OVER 3 MINUTES **" if total > 180 else ""))


if __name__ == "__main__":
    main()
