"""ffmpeg/ffprobe helpers and local faster-whisper transcription."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path


class ToolMissing(RuntimeError):
    pass


def require(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise ToolMissing(f"{tool} not found on PATH. Install ffmpeg (it ships ffprobe too): https://ffmpeg.org/download.html")
    return path


def log(msg: str) -> None:
    print(f"[amagi-clipper] {msg}", file=sys.stderr, flush=True)


def probe(path: Path) -> dict:
    """Return {'duration': float|None, 'has_video': bool, 'width': int|None, 'height': int|None}.

    Cover art in an mp3/m4a is a video stream flagged attached_pic; that does not count as video.
    """
    require("ffprobe")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe could not read {path}: {out.stderr.strip()[:300]}")
    return parse_probe(json.loads(out.stdout or "{}"))


def parse_probe(data: dict) -> dict:
    info = {"duration": None, "has_video": False, "has_audio": False, "width": None, "height": None}
    try:
        info["duration"] = float(data.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        pass
    for s in data.get("streams", []):
        kind = s.get("codec_type")
        if kind == "audio":
            info["has_audio"] = True
        elif kind == "video" and not s.get("disposition", {}).get("attached_pic"):
            if not info["has_video"]:
                info["has_video"] = True
                info["width"] = s.get("width")
                info["height"] = s.get("height")
    return info


def extract_audio(src: Path, dest: Path) -> Path:
    """Decode any input to 16 kHz mono 16-bit WAV (what Whisper wants)."""
    require("ffmpeg")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(dest)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not extract audio from {src}: {proc.stderr.strip()[:300]}")
    return dest


def load_wav(path: Path):
    """Read a 16 kHz mono s16 WAV into float32 samples.

    Handing faster-whisper samples instead of a path means it never decodes with PyAV,
    whose API changed in 19.x. ffmpeg already did the decoding.
    """
    import numpy as np

    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise RuntimeError(f"unexpected WAV format in {path}")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def pick_device(device: str) -> tuple[str, str]:
    """Map --device to (device, compute_type) for faster-whisper."""
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    return device, ("float16" if device == "cuda" else "int8")


def _run_whisper(wav: Path, model_size: str, dev: str, compute: str, language: str | None) -> dict:
    from faster_whisper import WhisperModel

    log(f"loading faster-whisper '{model_size}' on {dev} ({compute}); the first run downloads the model")
    model = WhisperModel(model_size, device=dev, compute_type=compute)
    segments, info = model.transcribe(load_wav(wav), language=language, vad_filter=True, word_timestamps=True)
    words = []
    for seg in segments:
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append({"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": text})
        log(f"transcribed to {fmt_ts(seg.end)}")
    return {"language": info.language, "duration": round(float(info.duration), 3), "model": model_size, "words": words}


def transcribe(wav: Path, model_size: str = "turbo", device: str = "auto", language: str | None = None,
               run=_run_whisper) -> dict:
    """Transcribe with word timestamps. Returns {'language', 'duration', 'model', 'words': [...]}.

    With device 'auto', a GPU that is present but unusable (missing cuBLAS/cuDNN, out of memory)
    falls back to the CPU instead of failing the run.
    """
    dev, compute = pick_device(device)
    try:
        return run(wav, model_size, dev, compute, language)
    except RuntimeError as e:
        if device != "auto" or dev != "cuda":
            raise
        log(f"GPU failed ({str(e).strip()[:120]}); falling back to CPU")
        return run(wav, model_size, "cpu", "int8", language)


def fmt_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
