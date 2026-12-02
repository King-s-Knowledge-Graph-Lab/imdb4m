"""Shared pieces of the W2 person-audio steps: file naming, ffprobe/ffmpeg wrappers, WAV level, manifests."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import shutil
import socket
import subprocess
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RESULTS = REPO / "results" / "w2_person_audio"
SAMPLE_RATE = 48_000
CHUNK_SECONDS = 10
SILENCE_DBFS = -60.0
FLAGS = ("ok", "silent", "no_audio_stream", "failed")
WITH_AUDIO = ("ok", "silent")
ROW_FIELDS = ("entity_id", "video_iri", "video_file", "wav_file", "duration_s", "flag")

PERSON_DIR_RE = re.compile(r"^nm\d+$")
VIDEO_FILE_RE = re.compile(r"^(vi\d+)_.*\.mp4$", re.IGNORECASE)
WAV_FILE_RE = re.compile(r"^(nm\d+)_audio_(vi\d+)\.wav$")


def video_iri(vi_id: str) -> str:
    return f"https://www.imdb.com/video/{vi_id}/"


def person_iri(nm_id: str) -> str:
    return f"https://www.imdb.com/name/{nm_id}/"


def wav_name(nm_id: str, vi_id: str) -> str:
    """D18 convention: ``<nm id>_audio_<vi id>.wav``."""
    return f"{nm_id}_audio_{vi_id}.wav"


def vi_from_iri(iri: str) -> Optional[str]:
    m = re.search(r"/video/(?:imdb/)?(vi\d+)", iri or "")
    return m.group(1) if m else None


def person_videos(media_dir: Path) -> List[Dict[str, str]]:
    """Every ``<media_dir>/nm*/videos/*.mp4``, sorted; ``vi_id`` is None when the name does not match."""
    out = []
    for pdir in sorted(p for p in media_dir.iterdir() if p.is_dir() and PERSON_DIR_RE.match(p.name)):
        vdir = pdir / "videos"
        if not vdir.is_dir():
            continue
        for f in sorted(vdir.iterdir()):
            if f.is_file() and f.suffix.lower() == ".mp4":
                m = VIDEO_FILE_RE.match(f.name)
                out.append({"entity_id": pdir.name, "vi_id": m.group(1) if m else None,
                            "path": f, "rel": str(f.relative_to(media_dir))})
    return out


def existing_person_audio_dirs(media_dir: Path) -> List[str]:
    return sorted(p.name for p in media_dir.iterdir()
                  if p.is_dir() and PERSON_DIR_RE.match(p.name) and (p / "audio").exists())


# --------------------------------------------------------------------------- ffmpeg

def require_tools() -> Dict[str, str]:
    tools = {t: shutil.which(t) for t in ("ffmpeg", "ffprobe")}
    missing = [t for t, p in tools.items() if not p]
    if missing:
        raise RuntimeError(f"not on PATH: {', '.join(missing)}")
    return tools


def ffmpeg_version() -> str:
    try:
        return subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    except Exception:
        return "unknown"


def probe(path: Path, timeout: float = 60) -> Dict:
    """Container duration and the first audio stream (codec, sample rate, channels) of ``path``."""
    cmd = ["ffprobe", "-v", "error", "-show_entries",
           "format=duration:stream=index,codec_type,codec_name,sample_rate,channels", "-of", "json", str(path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "ffprobe timeout"}
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr.strip()[-500:]}
    info = json.loads(res.stdout or "{}")
    audio = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    dur = info.get("format", {}).get("duration")
    out = {"ok": True, "duration_s": float(dur) if dur not in (None, "N/A") else None,
           "audio_streams": len(audio), "codec": None, "sample_rate": None, "channels": None}
    if audio:
        a = audio[0]
        out.update(codec=a.get("codec_name"), sample_rate=int(a["sample_rate"]) if a.get("sample_rate") else None,
                   channels=a.get("channels"))
    return out


def extract_wav(video: Path, wav: Path, timeout: float = 1800) -> Optional[str]:
    """``ffmpeg -i <video> -vn -ac 1 -ar 48000 -c:a pcm_s16le <wav>``; returns None or the error message.

    Writes to ``<wav>.part`` and renames, so an interrupted run never leaves a truncated WAV under the final name.
    """
    part = wav.with_name(wav.name + ".part")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
           "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", str(part)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        part.unlink(missing_ok=True)
        return "ffmpeg timeout"
    if res.returncode != 0 or not part.exists() or part.stat().st_size <= 44:
        part.unlink(missing_ok=True)
        return (res.stderr.strip() or f"ffmpeg exit {res.returncode}, no output")[-500:]
    part.rename(wav)
    return None


def wav_stats(path: Path, block_frames: int = SAMPLE_RATE * 30) -> Dict:
    """Duration, RMS level (dBFS over the whole clip; -inf for digital silence) and format of a 16-bit WAV."""
    with wave.open(str(path), "rb") as w:
        rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        if width != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {8 * width}-bit")
        sq = 0.0
        while True:
            buf = w.readframes(block_frames)
            if not buf:
                break
            x = np.frombuffer(buf, dtype="<i2").astype(np.float64)
            sq += float(np.dot(x, x))
    samples = n * ch
    rms = math.sqrt(sq / samples) / 32768.0 if samples else 0.0
    return {"duration_s": n / rate if rate else 0.0, "sample_rate": rate, "channels": ch, "frames": n,
            "rms_dbfs": 20 * math.log10(rms) if rms > 0 else float("-inf")}


def n_chunks(frames: int, rate: int = SAMPLE_RATE, seconds: int = CHUNK_SECONDS) -> int:
    """Chunks of ``embeddings.audio_embedder.load_and_chunk_audio`` for a clip of ``frames`` samples."""
    return max(1, math.ceil(frames / (rate * seconds)))


# --------------------------------------------------------------------------- rows, stats, manifests

def read_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def distribution(values: Sequence[float]) -> Dict:
    if not len(values):
        return {"n": 0}
    v = np.asarray(values, dtype=float)
    return {"n": int(v.size), "min": float(v.min()), "p10": float(np.percentile(v, 10)),
            "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max()),
            "total_hours": float(v.sum() / 3600)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    p = Path(path).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=REPO).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def gpu_name() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       text=True, stderr=subprocess.DEVNULL).strip() or "none"
    except Exception:
        return "none"


def library_versions(extra: Sequence[str] = ()) -> Dict[str, str]:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for name in ("pyarrow", "rdflib", *extra):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            pass
    return out


def write_manifest(path: Path, task: str, argv: Sequence[str], inputs: Sequence[Path], outputs: Sequence[Path],
                   started: float, seed: Optional[int] = None, extra_libs: Sequence[str] = (),
                   hash_inputs: bool = True, **extra) -> None:
    import time

    manifest = {
        "task": task,
        "git_commit": git_commit(),
        "command": " ".join(argv),
        "inputs": [{"path": rel(p), "sha256": sha256(Path(p)) if hash_inputs and Path(p).is_file() else None}
                   for p in inputs],
        "outputs": [{"path": rel(p), "sha256": sha256(Path(p)), "bytes": Path(p).stat().st_size}
                    for p in outputs if Path(p).is_file()],
        "seeds": {"global": seed},
        "machine": socket.gethostname(),
        "gpu": gpu_name(),
        "started": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - started, 1),
        "library_versions": library_versions(extra_libs),
        "ffmpeg": ffmpeg_version() if shutil.which("ffmpeg") else None,
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def json_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def kg_person_video_links(kg_path: Path):
    """``(persons_with_video, links, video_objects)`` from the KG: ``links`` = {(nm, vi)} of
    ``<Person> schema:video <video>``; ``video_objects`` = vi IDs typed ``schema:VideoObject``."""
    from rdflib import RDF, URIRef

    from scripts.utils.kg_io import load_kg

    S = "http://schema.org/"
    g = load_kg(kg_path)
    persons = {s for s in g.subjects(RDF.type, URIRef(S + "Person"))}
    links = set()
    for s, o in g.subject_objects(URIRef(S + "video")):
        m = re.match(r"^https://www\.imdb\.com/name/(nm\d+)/$", str(s))
        vi = vi_from_iri(str(o))
        if s in persons and m and vi:
            links.add((m.group(1), vi))
    videos = {vi_from_iri(str(s)) for s in g.subjects(RDF.type, URIRef(S + "VideoObject"))} - {None}
    return g, links, videos
