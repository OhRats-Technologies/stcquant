"""Build site/js/script.js from site/SCRIPT.md and (optionally) synthesize narration audio.

    python3 site/tools/build_script.py            # write js/script.js only
    python3 site/tools/build_script.py --audio    # also synthesize missing audio/<hash>.mp3

Audio uses OpenRouter's /api/v1/audio/speech (OPENROUTER_API_KEY from ~/.hermes/.env or the
environment). Files are named by a hash of the spoken text and voice, so editing a line only
regenerates that line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SITE = pathlib.Path(__file__).resolve().parent.parent
MODEL = "google/gemini-3.8-flash-lite-tts"
VOICE = "Charon"
# Style direction sent in the API's instructions field; it is not spoken.
INSTRUCTIONS = "Conversational technical explainer talking to a colleague. Natural, moderately brisk pace with varied intonation. Not an announcer."

# Spoken forms for tokens a TTS voice tends to mangle. Subtitles keep the written form.
SPOKEN = [
    (r"Qwen3-4B", "Qwen 3, 4 B"),
    (r"\brANS\b", "R-ANS"),
    (r"\bKV\b", "K V"),
    (r"\bKL\b", "K L"),
    (r"\bKVarN\b", "K Varn"),
    (r"\bSDPA\b", "S D P A"),
    (r"\bRTX 3090\b", "R T X thirty ninety"),
    (r"\bGPUs\b", "G P Us"),
    (r"\bGPU\b", "G P U"),
    (r"\bXOR\b", "X-OR"),
    (r"\bE8\b", "E 8"),
    (r"\bLean 4\b", "Lean four"),
    (r"\bmod 8\b", "mod eight"),
    (r"\bD log D\b", "D log D"),
    (r"\bs-star\b", "s star"),
    (r"128-dimensional", "128 dimensional"),
    (r"1536-dimensional", "1536 dimensional"),
    (r"32-bit", "32 bit"),
    (r"(\d)%", r"\1 percent"),
]


def spoken(text: str) -> str:
    for pat, rep in SPOKEN:
        text = re.sub(pat, rep, text)
    return text


def parse(md: str) -> list[dict]:
    chapters: list[dict] = []
    for line in md.splitlines():
        if line.startswith("## "):
            chapters.append({"title": line[3:].split(" ", 1)[1].strip(), "lines": []})
            continue
        m = re.match(r"^\d+\.\s+(.*)$", line)
        if m and chapters:
            text = m.group(1).strip()
            play = text.startswith("[play]")
            text = text.removeprefix("[play]").strip()
            say = spoken(text)
            h = hashlib.sha1(f"{MODEL}|{VOICE}|{INSTRUCTIONS}|{say}".encode()).hexdigest()[:12]
            chapters[-1]["lines"].append({"text": text, "say": say, "play": play, "audio": f"audio/{h}.mp3"})
    return chapters


def api_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = pathlib.Path(os.path.expanduser("~/.hermes/.env"))
    for line in env.read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("OPENROUTER_API_KEY not found")


def synth(line: dict, key: str) -> str:
    out = SITE / line["audio"]
    if out.exists():
        return "cached"
    body = json.dumps({"model": MODEL, "input": line["say"], "voice": VOICE, "instructions": INSTRUCTIONS, "response_format": "wav"}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/audio/speech", data=body,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                wav = r.read()
            break
        except Exception as e:  # noqa: BLE001 - retry transient API errors
            if attempt == 2:
                return f"FAILED {e}"
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        tmp.write(wav)
        tmp.flush()
        # trim leading/trailing silence, normalize loudness, encode small mono mp3
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp.name, "-af",
                        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,areverse,"
                        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,areverse,"
                        "loudnorm=I=-17:TP=-1.5:LRA=7",
                        "-ar", "24000", "-ac", "1", "-b:a", "64k", str(out)], check=True)
    return "ok"


def duration(path: pathlib.Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return round(float(r.stdout.strip()), 3)
    except ValueError:
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", action="store_true")
    args = ap.parse_args()
    chapters = parse((SITE / "SCRIPT.md").read_text())
    if args.audio:
        (SITE / "audio").mkdir(exist_ok=True)
        key = api_key()
        lines = [ln for ch in chapters for ln in ch["lines"]]
        with ThreadPoolExecutor(6) as ex:
            for ln, status in zip(lines, ex.map(lambda ln: synth(ln, key), lines)):
                if status != "cached":
                    print(status, ln["audio"], ln["text"][:60])
    for ch in chapters:
        for ln in ch["lines"]:
            p = SITE / ln["audio"]
            ln["dur"] = duration(p) if p.exists() else 0
            if not p.exists():
                ln["audio"] = None
            del ln["say"]
    js = "// Generated by tools/build_script.py from SCRIPT.md. Do not edit by hand.\nexport const SCRIPT = " + json.dumps(chapters, indent=1, ensure_ascii=False) + ";\n"
    (SITE / "js" / "script.js").write_text(js)
    n = sum(len(c["lines"]) for c in chapters)
    a = sum(1 for c in chapters for ln in c["lines"] if ln["audio"])
    print(f"{len(chapters)} chapters, {n} lines, {a} with audio")


if __name__ == "__main__":
    main()
