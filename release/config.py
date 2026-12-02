"""Shared paths + constants for the release pipeline.

All paths resolve from the project root so the pipeline can be invoked
from anywhere (``python -m release``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

PRUNED_KG = PROJECT_ROOT / "data" / "kg" / "imdb_kg_cleaned.pruned.ttl"
FAILED_KG = PROJECT_ROOT / "data" / "kg" / "imdb_kg_failed_media.ttl"
SIDECAR_MANIFEST = PROJECT_ROOT / "output" / "kg_cleanup" / "manifest.json"

EMBED_DIR = PROJECT_ROOT / "embeddings_output"
IMAGE_PARQUET = EMBED_DIR / "image_embeddings.parquet"
VIDEO_PARQUET = EMBED_DIR / "video_embeddings.parquet"
AUDIO_PARQUET = EMBED_DIR / "audio_embeddings.parquet"
TEXT_PARQUET = EMBED_DIR / "text_embeddings.parquet"
EMBEDDINGS_H5 = EMBED_DIR / "embeddings.h5"

MOVIES_DIR = PROJECT_ROOT / "data" / "movies"

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

RELEASE_ROOT = PROJECT_ROOT / "release_output"
BUNDLE_NAME = "imdb4m-release-v1"
BUNDLE_DIR = RELEASE_ROOT / BUNDLE_NAME
ALIGNMENT_REPORT = RELEASE_ROOT / "alignment_report.json"
EMBEDDINGS_CARD = RELEASE_ROOT / "embeddings_card.json"
ENHANCED_H5 = RELEASE_ROOT / "embeddings.enhanced.h5"
MANIFEST_SHA = RELEASE_ROOT / "MANIFEST.sha256"

# ---------------------------------------------------------------------------
# Embedding model metadata (keep in sync with embeddings/config.py)
# ---------------------------------------------------------------------------

IMAGE_MODEL_ID = "openai/clip-vit-large-patch14"
VIDEO_MODEL_ID = "microsoft/xclip-base-patch32"
AUDIO_MODEL_ID = "laion/larger_clap_music_and_speech"
TEXT_MODEL_ID = "BAAI/bge-large-en-v1.5"

IMAGE_EMBED_DIM = 768
VIDEO_EMBED_DIM = 512
AUDIO_EMBED_DIM = 512
TEXT_EMBED_DIM = 1024

# Pinned HF revisions.  Left empty by default -- fill with actual commit
# SHAs at release time if known.  ``main`` means the snapshot of the
# model as it existed on HuggingFace at embedding time.
MODEL_REVISIONS = {
    IMAGE_MODEL_ID: "main",
    VIDEO_MODEL_ID: "main",
    AUDIO_MODEL_ID: "main",
    TEXT_MODEL_ID: "main",
}

SCHEMA_NS = "http://schema.org/"

# ---------------------------------------------------------------------------
# v1.2 Zenodo package (W7b, docs/handovers/HANDOVER_W7_reuse_and_release.md Section 7)
# ---------------------------------------------------------------------------

V12_PACKAGE_DIR = PROJECT_ROOT / "release" / "v1.2"
V12_EMBED_DIR = EMBED_DIR / "v1.2"
V12_EMBED_MANIFEST = PROJECT_ROOT / "results" / "v12_merge" / "embeddings_manifest.json"
V12_KG_DIR = PROJECT_ROOT / "data" / "kg" / "v1.2"
V12_SYNOPSES = PROJECT_ROOT / "data" / "text" / "synopses" / "synopsis.json"
V12_ANALYSIS_INPUTS_V2 = PROJECT_ROOT / "results" / "v12_merge" / "analysis_inputs_v2"
# SHA-256 and size of the year-masked text tables (eval-v2 Part A); they are not in V12_EMBED_MANIFEST.
V12_YEARMASK_REPORT = V12_ANALYSIS_INPUTS_V2 / "yearmask_report.json"
V12_W6_DIR = PROJECT_ROOT / "results" / "w6"

ARTICLE_TITLE = "IMDB4M: a Multimodal Knowledge Graph of Movies with Linked Media and Embeddings"
GITHUB_REPO = "https://github.com/King-s-Knowledge-Graph-Lab/imdb4m"
# As reported by the Zenodo API for record 20057840: 20057840 is the v1.1 version DOI, 20057839 the concept DOI.
ZENODO_V11_RECORD = "https://zenodo.org/records/20057840"
ZENODO_V11_VERSION_DOI = "10.5281/zenodo.20057840"
ZENODO_CONCEPT_DOI = "10.5281/zenodo.20057839"
# Reserved on 17 Nov 2026 as the new version of record 20057840.
ZENODO_V12_VERSION_DOI = "10.5281/zenodo.24309527"
ZENODO_V12_URL = f"https://doi.org/{ZENODO_V12_VERSION_DOI}"
V12_FLAT_DIR = PROJECT_ROOT / "release" / "v1.2_flat"
V12_ZENODO_METADATA = PROJECT_ROOT / "release" / "zenodo_metadata_v1.2.json"


@dataclass
class AudioKGRecord:
    """Minimal audio record pulled from the pruned KG."""

    entity_id: str
    title: str
    artists: tuple


IMAGE_EXT = ".jpg"
