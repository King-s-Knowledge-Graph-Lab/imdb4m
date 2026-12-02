"""W2 person audio on synthetic clips (HANDOVER_W2_person_audio.md, Section 1): a normal clip (sine over a blank
video, shared by two persons), a clip without an audio stream, and a clip of digital silence."""
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")

from scripts.w2 import audio_triples, common, coverage, embed_audio, extract_audio, inventory, listening_sheet  # noqa: E402
from scripts.w2 import listening_summary  # noqa: E402

DUR = 25
KG = """@prefix schema: <http://schema.org/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
<https://www.imdb.com/name/nm0000001/> a schema:Person ; schema:name "Alice A" ; schema:description "bio" ;
    schema:image <https://www.imdb.com/name/nm0000001/mediaviewer/rm1/> ;
    schema:video <https://www.imdb.com/video/vi111/> .
<https://www.imdb.com/name/nm0000002/> a schema:Person ; schema:name "Bob B" ; schema:description "bio" ;
    schema:video <https://www.imdb.com/video/vi222/> .
<https://www.imdb.com/name/nm0000003/> a schema:Person ; schema:name "Carol C" ; schema:description "bio" ;
    schema:video <https://www.imdb.com/video/vi333/> .
<https://www.imdb.com/name/nm0000004/> a schema:Person ; schema:name "Dan D" ; schema:description "bio" ;
    schema:video <https://www.imdb.com/video/vi111/> .
<https://www.imdb.com/name/nm0000005/> a schema:Person ; schema:name "Eve E" ; schema:description "bio" .
<https://www.imdb.com/name/nm0000001/mediaviewer/rm1/> a schema:ImageObject .
<https://www.imdb.com/video/vi111/> a schema:VideoObject ; schema:name "Normal clip" .
<https://www.imdb.com/video/vi222/> a schema:VideoObject ; schema:name "Mute clip" .
<https://www.imdb.com/video/vi333/> a schema:VideoObject ; schema:name "Silent clip" .
<https://www.imdb.com/title/tt0000001/> a schema:Movie ; schema:audio [ a schema:MusicRecording ] .
"""
PAIRS = [("nm0000001", "vi111", "Normal"), ("nm0000002", "vi222", "NoAudio"), ("nm0000003", "vi333", "Silence"),
         ("nm0000004", "vi111", "Normal")]


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    root = tmp_path_factory.mktemp("w2clips")
    video = ["-f", "lavfi", "-i", f"color=c=black:s=64x64:r=5:d={DUR}"]
    enc = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    ffmpeg(*video, "-f", "lavfi", "-i", f"sine=frequency=440:duration={DUR}", *enc, "-c:a", "aac", "-shortest",
           str(root / "normal.mp4"))
    ffmpeg(*video, *enc, "-an", str(root / "noaudio.mp4"))
    ffmpeg(*video, "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo", "-t", str(DUR), *enc, "-c:a", "aac",
           "-shortest", str(root / "silence.mp4"))
    return root


@pytest.fixture
def media(tmp_path, clips):
    src = {"Normal": "normal.mp4", "NoAudio": "noaudio.mp4", "Silence": "silence.mp4"}
    mdir = tmp_path / "media"
    for nm, vi, kind in PAIRS:
        d = mdir / nm / "videos"
        d.mkdir(parents=True)
        shutil.copy(clips / src[kind], d / f"{vi}_{kind}_Clip.mp4")
    (mdir / "tt0000001" / "audio").mkdir(parents=True)  # movie soundtracks are not person audio
    kg = tmp_path / "kg.ttl.gz"
    with gzip.open(kg, "wt", encoding="utf-8") as fh:
        fh.write(KG)
    emb = tmp_path / "emb"
    emb.mkdir()
    write_table(emb / "video_embeddings.parquet",
                [(nm, f"https://www.imdb.com/video/{vi}/", f"{vi}_{k}_Clip.mp4") for nm, vi, k in PAIRS]
                + [("tt0000001", "https://www.imdb.com/video/vi999/", "vi999_Trailer.mp4")])
    write_table(emb / "image_embeddings.parquet", [("nm0000001", "https://x/rm1.jpg", "rm1.jpg")])
    write_table(emb / "text_embeddings.parquet", [("tt0000001", "", "tt0000001_abstract.txt")])
    cache = tmp_path / "entity_cache.json"
    cache.write_text(json.dumps({"entities": {
        nm: {"uri": f"https://www.imdb.com/name/{nm}/", "videos": [{"embed_url": f"https://www.imdb.com/video/{vi}/"}]}
        for nm, vi, _ in PAIRS}}))
    return {"media": mdir, "kg": kg, "emb": emb, "cache": cache, "out": tmp_path / "results"}


def write_table(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"entity_id": [r[0] for r in rows], "source_url": [r[1] for r in rows],
                             "filename": [r[2] for r in rows]}), str(path))


class FakeClap:
    """Deterministic stand-in for AudioEmbedder: a unit vector seeded by the WAV content."""
    model_id = "laion/larger_clap_music_and_speech"
    device = "cpu"

    def __init__(self):
        self.failures, self.calls = [], 0

    def embed(self, items):
        for it in items:
            self.calls += 1
            seed = int(hashlib.sha256(Path(it.filepath).read_bytes()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
            yield it, v / np.linalg.norm(v)


def extract(m, *extra):
    return extract_audio.main(["--media-dir", str(m["media"]), "--out-dir", str(m["out"]), "--workers", "2", *extra])


def test_inventory(media):
    assert inventory.main(["--media-dir", str(media["media"]), "--embed-dir", str(media["emb"]),
                           "--kg", str(media["kg"]), "--out-dir", str(media["out"])]) == 0
    r = json.loads((media["out"] / "inventory.json").read_text())
    assert r["video_table"]["nm_rows"] == 4 and r["video_table"]["nm_distinct_source_url"] == 3
    assert r["image_table"]["nm_rows"] == 1 and r["text_table"]["nm_rows"] == 0
    assert r["files"]["person_video_files"] == 4 and r["kg"]["person_video_links"] == 4
    assert r["kg"]["videos_shared_by_several_persons"] == 1
    assert r["probe"]["with_audio_stream"] == 3 and r["probe"]["without_audio_stream"] == 1
    assert r["match"]["files_vs_video_table"]["only_in_files"] == 0 and r["check"]["sources_agree_within_tolerance"]


def test_extraction_flags_format_and_resume(media):
    assert extract(media) == 3  # 1 of 4 videos has no audio stream: > 5%, so the run stops for a manual check
    rows = common.read_rows(media["out"] / "extraction_rows.csv")
    assert list(rows[0]) == list(common.ROW_FIELDS)
    flags = {(r["entity_id"], r["flag"]) for r in rows}
    assert flags == {("nm0000001", "ok"), ("nm0000002", "no_audio_stream"), ("nm0000003", "silent"),
                     ("nm0000004", "ok")}
    wav = media["media"] / "nm0000001" / "audio" / "nm0000001_audio_vi111.wav"
    s = common.wav_stats(wav)
    assert (s["sample_rate"], s["channels"]) == (48000, 1) and abs(s["duration_s"] - DUR) < 0.2
    assert abs(s["rms_dbfs"] - 20 * np.log10(1 / 8 / np.sqrt(2))) < 0.2  # lavfi sine: amplitude 1/8
    assert common.wav_stats(media["media"] / "nm0000003/audio/nm0000003_audio_vi333.wav")["rms_dbfs"] == float("-inf")
    assert not (media["media"] / "nm0000002" / "audio").exists()  # no WAV for no_audio_stream
    no_audio = next(r for r in rows if r["flag"] == "no_audio_stream")
    assert no_audio["wav_file"] == "" and abs(float(no_audio["duration_s"]) - DUR) < 0.5
    rep = json.loads((media["out"] / "extraction_report.json").read_text())
    assert rep["flags"] == {"ok": 2, "silent": 1, "no_audio_stream": 1, "failed": 0}
    assert rep["flags_distinct_videos"]["ok"] == 1 and rep["digital_silence"] == 1
    assert "total_hours" not in rep["rms_dbfs"] and "total_hours" in rep["wav_duration_s"]
    assert rep["above_5_percent"]
    # audio/ folders now exist: a second run must refuse, --resume must reproduce the rows
    assert extract(media) == 2
    before = (media["out"] / "extraction_rows.csv").read_text()
    assert extract(media, "--resume") == 3
    assert (media["out"] / "extraction_rows.csv").read_text() == before


def test_extraction_refuses_foreign_audio_files(media):
    d = media["media"] / "nm0000001" / "audio"
    d.mkdir()
    (d / "something_else.wav").write_bytes(b"x")
    assert extract(media) == 2
    assert extract(media, "--resume") == 2


def test_embedding_mirror_and_shared_videos(media):
    extract(media)
    fake = FakeClap()
    out = media["out"] / "emb_out"
    r = embed_audio.run(media["media"], media["out"] / "extraction_rows.csv", media["emb"] / "video_embeddings.parquet",
                        out, media["out"], fake, cache=media["cache"])
    assert r["rows_written"] == 3 and r["distinct_wavs_encoded"] == 2 and fake.calls == 2
    assert r["mirror_check"]["ok"] and r["mirror_check"]["excused_no_audio_or_failed"] == 1
    assert r["scanner_check"]["ok"]
    assert r["shared_videos"] == 1 and r["shared_videos_with_different_wav_content"] == []
    assert r["chunks_per_clip"]["median"] == 3  # 25 s -> chunks of 10 + 10 + 5 s

    import h5py
    import pyarrow.parquet as pq

    t = pq.read_table(out / "person_audio_embeddings.parquet")
    assert t.column_names == list(embed_audio.COLUMNS)
    d = t.to_pydict()
    assert d["entity_id"] == ["nm0000001", "nm0000003", "nm0000004"]
    assert d["kg_uri"][0] == "https://www.imdb.com/name/nm0000001/"
    assert d["source_url"] == ["https://www.imdb.com/video/vi111/", "https://www.imdb.com/video/vi333/",
                               "https://www.imdb.com/video/vi111/"]
    assert d["filename"][0] == "nm0000001_audio_vi111.wav" and d["flag"] == ["ok", "silent", "ok"]
    assert d["embedding"][0] == d["embedding"][2] and len(d["embedding"][0]) == 512
    with h5py.File(out / "embeddings.h5") as hf:
        assert hf["person_audio/embeddings"].shape == (3, 512)
        assert [x.decode() for x in hf["person_audio/flag"][:]] == ["ok", "silent", "ok"]


def test_scanner_person_audio_source_url(tmp_path):
    from embeddings.scanner import MediaScanner

    a = tmp_path / "media" / "nm0000001" / "audio"
    a.mkdir(parents=True)
    (a / "nm0000001_audio_vi123.wav").write_bytes(b"")
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"entities": {"nm0000001": {
        "uri": "https://www.imdb.com/name/nm0000001", "audio": [],
        "videos": [{"embed_url": "https://www.imdb.com/video/vi1234/"},
                   {"embed_url": "https://www.imdb.com/video/vi123"}]}}}))
    items = list(MediaScanner(str(tmp_path / "media"), str(cache)).scan(["audio"]))
    assert [(i.entity_id, i.kg_uri, i.source_url) for i in items] == [
        ("nm0000001", "https://www.imdb.com/name/nm0000001/", "https://www.imdb.com/video/vi123/")]


def test_listening_sheet(media):
    extract(media)
    out = media["out"] / "listening_sheet.csv"
    args = ["--rows", str(media["out"] / "extraction_rows.csv"), "--kg", str(media["kg"]), "--out", str(out),
            "--n", "3", "--media-dir", str(media["media"]), "--copy-to", str(media["out"] / "clips")]
    assert listening_sheet.main(args) == 0
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0]) == list(listening_sheet.SHEET_FIELDS)
    assert [r["sample_no"] for r in rows] == ["1", "2", "3"]
    shared = next(r for r in rows if r["video_iri"].endswith("vi111/"))
    assert shared["entity_id"] == "nm0000001;nm0000004" and shared["person_name"] == "Alice A;Dan D"
    assert shared["video_name"] == "Normal clip" and shared["category"] == ""
    assert len(list((media["out"] / "clips").iterdir())) == 2  # the mute clip has no WAV
    assert listening_sheet.main(args) == 2  # never overwrite a (possibly filled) sheet
    assert listening_sheet.sample_videos(common.read_rows(media["out"] / "extraction_rows.csv"), 3, 0) == \
        [r["video_iri"] for r in rows]


def test_coverage_and_analysis_input(media):
    extract(media)
    out = media["out"] / "emb_out"
    embed_audio.run(media["media"], media["out"] / "extraction_rows.csv", media["emb"] / "video_embeddings.parquet",
                    out, media["out"], FakeClap())
    assert coverage.main(["--table", str(out / "person_audio_embeddings.parquet"), "--kg", str(media["kg"]),
                          "--out-dir", str(media["out"])]) == 0
    cov = json.loads((media["out"] / "coverage.json").read_text())
    assert cov["person_tier"] == 5
    assert cov["persons"] == {"text": 5, "images": 1, "videos": 4, "audio": 2}
    assert cov["persons_with_audio_ok_or_silent"] == 3 and cov["all_four"] == 1
    import pyarrow.parquet as pq

    t = pq.read_table(media["out"] / "analysis_inputs" / "person_audio.parquet").to_pydict()
    assert t["entity_id"] == ["nm0000001", "nm0000004"]
    assert abs(np.linalg.norm(t["audio"][0]) - 1) < 1e-6 and t["audio"][0] == t["audio"][1]


def test_audio_triples(media, tmp_path):
    extract(media)
    out = tmp_path / "person_audio_v1.2.ttl.gz"
    args = ["--rows", str(media["out"] / "extraction_rows.csv"), "--kg", str(media["kg"]), "--out", str(out),
            "--report-dir", str(media["out"])]
    assert audio_triples.main(args) == 0
    r = json.loads((media["out"] / "audio_triples_report.json").read_text())
    assert r["audio_nodes"] == 2 and r["triples"] == 6 and r["added_triples"] == 6
    assert r["distinct_videos_without_audio"] == 1 and r["ok"]
    text = gzip.open(out, "rt").read()
    assert "_:audio_vi111 a schema:AudioObject" in text and "vi222" not in text
    assert text.index("vi111") < text.index("vi333")
    first = out.read_bytes()
    assert audio_triples.main(args) == 0 and out.read_bytes() == first  # byte-reproducible


def _sheet(cats, music, flags=None):
    flags = flags or ["ok"] * len(cats)
    return [{"sample_no": str(i), "category": k, "music_present": m, "flag": f}
            for i, (k, m, f) in enumerate(zip(cats, music, flags), 1)]


def test_wilson_interval():
    lo, hi = listening_summary.wilson(10, 50)
    assert abs(lo - 0.1124) < 1e-3 and abs(hi - 0.3304) < 1e-3
    assert abs(listening_summary.wilson(0, 50)[0]) < 1e-12 and abs(listening_summary.wilson(50, 50)[1] - 1) < 1e-12


def test_listening_summary_expected_sample():
    cats = ["own_voice"] * 10 + ["other_speech"] * 35 + ["music_only"] * 5
    s = listening_summary.summarise(_sheet(cats, ["yes"] * 49 + ["no"]))
    assert {k: v["count"] for k, v in s["categories"].items()} == {
        "own_voice": 10, "other_speech": 35, "music_only": 5, "no_usable_audio": 0}
    assert s["music_present"]["count"] == 49 and s["go_no_go"]["decision"] == "go"
    a = s["silent_flag_vs_no_usable_audio"]
    assert a["silent_clips_in_sample"] == 0 and "note" in a and a["agreement"] == 1.0


def test_listening_summary_rule_and_agreement():
    cats = ["no_usable_audio"] * 10 + ["other_speech"] * 40
    assert listening_summary.summarise(_sheet(cats, ["no"] * 50))["go_no_go"]["decision"] == "go"
    cats = ["no_usable_audio"] * 11 + ["other_speech"] * 39
    flags = ["silent"] * 2 + ["ok"] * 47 + ["silent"]
    s = listening_summary.summarise(_sheet(cats, ["no"] * 50, flags))
    assert s["go_no_go"]["decision"] == "no-go"
    a = s["silent_flag_vs_no_usable_audio"]
    assert (a["silent_and_no_usable_audio"], a["silent_but_usable"], a["not_silent_but_no_usable_audio"]) == (2, 1, 9)
    assert "note" not in a


def test_listening_summary_rejects_unfilled_rows():
    with pytest.raises(ValueError):
        listening_summary.summarise(_sheet(["own_voice", ""], ["yes", "yes"]))
