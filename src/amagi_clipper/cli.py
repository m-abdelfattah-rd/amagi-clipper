"""amagi-clipper - cut a long recording into vertical 9:16 clips with burned-in captions.

Transcribes locally with faster-whisper, scores every 20-75 s run of whole sentences
for how well it stands alone, and renders the top N with ffmpeg. No API key.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from . import __version__
from .captions import build_ass, build_srt, shift
from .media import ToolMissing, extract_audio, fmt_ts, log, probe, transcribe
from .render import LAYOUTS, render_clip
from .score import Clip, cut_points, rank


def parse_size(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d{2,5})x(\d{2,5})", text.strip().lower())
    if not m:
        raise argparse.ArgumentTypeError("size must look like 1080x1920")
    w, h = int(m.group(1)), int(m.group(2))
    if w % 2 or h % 2:
        raise argparse.ArgumentTypeError("width and height must be even numbers (H.264 needs that)")
    return w, h


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="amagi-clipper",
        description="Cut a long podcast, webinar or stream VOD into vertical 9:16 clips with burned-in "
                    "captions. Local faster-whisper + ffmpeg, no API key.",
    )
    p.add_argument("input", help="audio or video file (anything ffmpeg can read)")
    p.add_argument("-o", "--outdir", default="amagi_clipper_out", help="where run folders go (default: amagi_clipper_out)")
    p.add_argument("-n", "--count", type=int, default=5, help="how many clips to cut (default: 5)")
    p.add_argument("--min", dest="min_len", type=float, default=20.0, help="shortest clip in seconds (default: 20)")
    p.add_argument("--max", dest="max_len", type=float, default=75.0, help="longest clip in seconds (default: 75)")
    p.add_argument("--model", default="turbo", help="faster-whisper model: tiny, base, small, medium, turbo (default), large-v3")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="where whisper runs (default: auto, uses an NVIDIA GPU if present)")
    p.add_argument("--language", default=None, help="spoken language code such as en; default: detect")
    p.add_argument("--layout", default="auto", choices=("auto",) + LAYOUTS,
                   help="crop = fill the frame, blur = whole picture over a blurred copy, audiogram = waveform; "
                        "default: crop for video, audiogram for audio-only input")
    p.add_argument("--size", type=parse_size, default=(1080, 1920), help="output WIDTHxHEIGHT (default: 1080x1920)")
    p.add_argument("--font", default="Arial", help="caption font family (default: Arial)")
    p.add_argument("--font-size", type=int, default=None, help="caption font size in pixels (default: 5%% of height)")
    p.add_argument("--highlight", default="#FFD400", help="color of the word being spoken (default: #FFD400)")
    p.add_argument("--no-upper", action="store_true", help="keep caption case as spoken instead of UPPERCASE")
    p.add_argument("--no-headline", action="store_true", help="audiogram clips: leave out the hook headline at the top")
    p.add_argument("--transcript", type=Path, default=None, help="reuse a transcript.json from an earlier run instead of transcribing")
    p.add_argument("--dry-run", action="store_true", help="score and list clips, render nothing")
    p.add_argument("--version", action="version", version=f"amagi-clipper {__version__}")
    return p


def run_name(src: Path) -> str:
    name = re.sub(r"[^\w\-.]+", "_", src.stem).strip("._")
    return name[:80] or "recording"


def get_transcript(args, src: Path, run_dir: Path) -> dict:
    cached = run_dir / "transcript.json"
    if args.transcript:
        log(f"using transcript {args.transcript}")
        return json.loads(args.transcript.read_text(encoding="utf-8"))
    if cached.exists():
        data = json.loads(cached.read_text(encoding="utf-8"))
        stat = src.stat()
        if data.get("source_size") == stat.st_size and data.get("model") == args.model:
            log(f"reusing {cached} (same file, same model)")
            return data
    with tempfile.TemporaryDirectory(prefix="amagi_clipper_") as tmp:
        wav = extract_audio(src, Path(tmp) / "audio.wav")
        data = transcribe(wav, args.model, args.device, args.language)
    data["source"] = src.name
    data["source_size"] = src.stat().st_size
    cached.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def clip_record(rank_no: int, clip: Clip, start: float, end: float, file: str | None) -> dict:
    return {
        "rank": rank_no,
        "score": clip.score,
        "parts": clip.parts,
        "start": start,
        "end": end,
        "duration": round(end - start, 2),
        "file": file,
        "hook": clip.hook,
        "text": clip.text,
        "reasons": clip.reasons,
    }


def write_report(run_dir: Path, src: Path, records: list[dict], args) -> None:
    lines = [f"# Clips from {src.name}", "",
             f"{len(records)} clips, {args.min_len:g}-{args.max_len:g} s, ranked by score (out of 100).", ""]
    for r in records:
        lines += [
            f"## {r['rank']}. {r['score']:.1f} - [{fmt_ts(r['start'])} - {fmt_ts(r['end'])}] {r['duration']:.0f}s",
            "",
            f"- File: `{r['file']}`" if r["file"] else "- File: not rendered (--dry-run)",
            f"- Hook: \"{r['hook']}\"",
            "- Score parts: " + ", ".join(f"{k} {v:g}" for k, v in r["parts"].items()),
            "- Why: " + "; ".join(r["reasons"]),
            "",
            f"> {r['text']}",
            "",
        ]
    (run_dir / "clips.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "clips.json").write_text(json.dumps({"source": src.name, "clips": records}, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    src = Path(args.input)
    if not src.is_file():
        print(f"amagi-clipper: no such file: {src}", file=sys.stderr)
        return 2
    if args.count < 1 or args.min_len <= 0 or args.max_len < args.min_len:
        print("amagi-clipper: need --count >= 1 and 0 < --min <= --max", file=sys.stderr)
        return 2

    try:
        info = probe(src)
        if not info["has_audio"]:
            print(f"amagi-clipper: {src} has no audio track", file=sys.stderr)
            return 2
        run_dir = Path(args.outdir) / run_name(src)
        run_dir.mkdir(parents=True, exist_ok=True)
        data = get_transcript(args, src, run_dir)
        clips = rank(data["words"], args.count, args.min_len, args.max_len)
        if not clips:
            print(f"amagi-clipper: no {args.min_len:g}-{args.max_len:g} s stretch of whole sentences found "
                  f"({len(data['words'])} words transcribed). Try a lower --min.", file=sys.stderr)
            return 1

        layout = args.layout
        if layout == "auto":
            layout = "crop" if info["has_video"] else "audiogram"
        if layout != "audiogram" and not info["has_video"]:
            print(f"amagi-clipper: --layout {layout} needs a video track; {src.name} is audio-only", file=sys.stderr)
            return 2
        width, height = args.size

        records = []
        for i, clip in enumerate(clips, 1):
            start, end = cut_points(clip, info["duration"])
            stem = f"clip_{i:02d}"
            file = None
            if not args.dry_run:
                words = shift(clip.words, start)
                ass = build_ass(words, width, height, args.font, args.font_size, args.highlight,
                                upper=not args.no_upper, clip_end=end - start,
                                headline=clip.hook if layout == "audiogram" and not args.no_headline else None)
                log(f"rendering {stem} [{fmt_ts(start)}-{fmt_ts(end)}] score {clip.score:.1f}")
                render_clip(src, start, end - start, layout, width, height, run_dir, stem, ass)
                (run_dir / f"{stem}.srt").write_text(build_srt(words), encoding="utf-8")
                file = f"{stem}.mp4"
            records.append(clip_record(i, clip, start, end, file))
        write_report(run_dir, src, records, args)
    except ToolMissing as e:
        print(f"amagi-clipper: {e}", file=sys.stderr)
        return 2
    except (RuntimeError, ValueError, OSError) as e:
        print(f"amagi-clipper: {e}", file=sys.stderr)
        return 1

    for r in records:
        hook = r["hook"] if len(r["hook"]) <= 60 else r["hook"][:57] + "..."
        print(f"#{r['rank']}  {r['score']:5.1f}  {fmt_ts(r['start'])}-{fmt_ts(r['end'])}  {r['duration']:4.0f}s  "
              f"{r['file'] or '(dry run)'}  \"{hook}\"")
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
