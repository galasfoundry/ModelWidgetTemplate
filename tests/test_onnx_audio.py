"""ONNX catalog fields, GGUF backward compatibility, and audio windowing.

The real 25 MB Nocmig file is not downloaded here. Set NOCMIG_INTEGRATION=1
to run that check (it is skipped when the flag is unset, and also when the
download cannot reach Hugging Face).
"""

from __future__ import annotations

import io
import json
import os
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import paths
from app import create_app
from modelwidget import catalog, onnx_audio
from modelwidget.downloads import DownloadError
from modelwidget.settings import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, Settings


NOCMIG_SHA = "bfd8d82b0c61fc3aa9c19be96651acdd261c4f282150d6528cde1d05d23ddb0a"
LABELS_SHA = "ebcba8a78fa0295367b2c5aafa34424bf63f13c736f6e2d926d4a9552a4c7f8e"


def test_shipped_catalog_formats_and_nocmig_fields():
    data = catalog.load_catalog(catalog.CATALOG_PATH)
    assert data["invalid"] == []
    by_id = {entry["id"]: entry for entry in data["models"]}
    gguf = [entry for entry in data["models"] if entry.get("gguf_file")]
    assert len(gguf) == 4
    for entry in gguf:
        assert entry["format"] == "gguf"
        assert entry["kind"] == "chat"
        assert entry["task"] == "text-generation"
        assert entry["backend"] == "llama_cpp"
        assert catalog.files_to_fetch(entry) == [entry["gguf_file"]]
    for entry in data["models"]:
        if entry["format"] == "hf":
            assert entry["kind"] == entry["task"]
            assert catalog.files_to_fetch(entry) is None
    nocmig = by_id["nocmig-wildsonic"]
    assert nocmig["format"] == "onnx"
    assert nocmig["kind"] == "audio-classification"
    assert nocmig["task"] == "audio-classification"
    assert nocmig["backend"] == "onnxruntime"
    assert nocmig["onnx_file"] == "nocmig_fp32.onnx"
    assert nocmig["labels_file"] == "labels.txt"
    assert nocmig["sha256"] == NOCMIG_SHA
    assert nocmig["labels_sha256"] == LABELS_SHA
    assert nocmig["size_bytes"] == 25554206
    assert nocmig["input_name"] == "audio"
    assert nocmig["output_name"] == "scores"
    assert nocmig["input_sample_rate"] == 24000
    assert nocmig["input_length"] == 72000
    assert nocmig["input_seconds"] == 3
    assert nocmig["preprocessing"] == "raw-waveform"
    assert nocmig["score_activation"] == "none"
    assert nocmig["license"] == "CC BY-NC-SA 4.0"
    assert nocmig["license_note"] == (
        "CC BY-NC-SA 4.0: non-commercial use only, share-alike. "
        "Unofficial ONNX conversion of Chirpity's Nocmig model "
        "(by Matt Kirkland, https://chirpity.net/); not endorsed by the original author; "
        "regional accuracy not independently verified."
    )
    assert "300 MB" in nocmig["runtime_note"] and "48 ms" in nocmig["runtime_note"]
    assert "sigmoid" in nocmig["score_note"].lower()
    spec = catalog.audio_spec(nocmig)
    assert spec["activation"] == "none"
    assert spec["sample_rate"] == 24000 and spec["length"] == 72000
    assert catalog.files_to_fetch(nocmig) == ["nocmig_fp32.onnx", "labels.txt"]


def test_old_gguf_entry_without_format_still_works(tmp_path):
    """A catalog written before the format field still downloads and chats as GGUF."""
    old = {
        "id": "old-gguf",
        "name": "Old GGUF",
        "hf_id": "org/old-gguf",
        "revision": "b" * 40,
        "gguf_file": "old-Q4_K_M.gguf",
        "task": "text-generation",
        "backend": "llama_cpp",
        "status": "downloadable",
    }
    snapshot = {
        "id": "old-hf",
        "name": "Old snapshot",
        "hf_id": "org/old-hf",
        "revision": "c" * 40,
        "task": "text-generation",
        "backend": "transformers",
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"models": [old, snapshot, {**old, "id": "bad", "format": "banana"}]}), encoding="utf-8")
    data = catalog.load_catalog(path)
    assert [item["id"] for item in data["models"]] == ["old-gguf", "old-hf"]
    assert data["invalid"][0]["error"].startswith("unknown format")
    loaded = data["models"][0]
    assert loaded["format"] == "gguf" and loaded["kind"] == "chat"
    assert loaded["task"] == "text-generation"
    assert catalog.files_to_fetch(loaded) == ["old-Q4_K_M.gguf"]
    hf = data["models"][1]
    assert hf["format"] == "hf" and hf["kind"] == "text-generation"
    assert catalog.files_to_fetch(hf) is None


def _audio_entry(**overrides) -> dict:
    entry = {
        "id": "tiny-audio",
        "name": "Tiny audio",
        "hf_id": "org/tiny-audio",
        "revision": "d" * 40,
        "format": "onnx",
        "kind": "audio-classification",
        "task": "audio-classification",
        "backend": "onnxruntime",
        "category": "audio",
        "status": "downloadable",
        "onnx_file": "model.onnx",
        "labels_file": "labels.txt",
        "input_name": "audio",
        "output_name": "scores",
        "input_sample_rate": 8,
        "input_length": 8,
        "input_seconds": 1,
        "preprocessing": "raw-waveform",
        "score_activation": "none",
        "approx_size_mb": 1,
        "min_ram_gb": 1,
        "license_note": "Test licence.",
        "runtime_note": "Test runtime.",
    }
    entry.update(overrides)
    return entry


def test_audio_card_needs_runtime_but_still_downloads(tmp_path):
    caps = {
        "ram_total_gb": 4.0,
        "disk_free_mb": 10000.0,
        "backends": {"onnxruntime": False, "llama_cpp": True, "timm": True, "transformers": True},
    }
    missing = catalog.evaluate(_audio_entry(), caps, tmp_path)
    assert missing["card"] == "audio"
    assert missing["downloadable"] and not missing["compatible"]
    assert any("onnxruntime" in reason for reason in missing["reasons"])
    ready = catalog.evaluate(_audio_entry(), dict(caps, backends={"onnxruntime": True}), tmp_path)
    assert ready["compatible"] and ready["card"] == "audio"
    cqt = catalog.evaluate(_audio_entry(preprocessing="cqt"), dict(caps, backends={"onnxruntime": True}), tmp_path)
    assert cqt["downloadable"] and not cqt["compatible"]
    assert any("cqt" in reason for reason in cqt["reasons"])


def test_split_windows_pads_the_last_and_rejects_empty():
    exact = onnx_audio.split_windows(np.arange(8, dtype=np.float32), 8)
    assert exact.shape == (1, 8)
    short = onnx_audio.split_windows(np.arange(3, dtype=np.float32), 8)
    assert short.shape == (1, 8)
    assert np.all(short[0, 3:] == 0) and short[0, 0] == 0 and short[0, 2] == 2
    longer = onnx_audio.split_windows(np.arange(10, dtype=np.float32), 8)
    assert longer.shape == (2, 8)
    assert np.all(longer[1, 2:] == 0) and longer[1, 0] == 8 and longer[1, 1] == 9
    with pytest.raises(onnx_audio.AudioError, match="empty"):
        onnx_audio.split_windows(np.zeros(0, dtype=np.float32), 8)


def test_activation_and_top_n_across_windows():
    raw = np.array([[0.0, 2.0], [-2.0, 0.0]], dtype=np.float32)
    assert np.allclose(onnx_audio.apply_activation(raw, "none"), raw)
    sigmoid = onnx_audio.apply_activation(np.array([[0.0]], dtype=np.float32), "sigmoid")
    assert sigmoid.shape == (1, 1) and abs(float(sigmoid[0, 0]) - 0.5) < 1e-6
    # Two windows. Label 1 peaks in window 0, label 2 in window 1.
    scores = np.array(
        [
            [0.1, 0.9, 0.0],
            [0.2, 0.3, 0.4],
        ],
        dtype=np.float32,
    )
    rows = onnx_audio.top_labels(scores, ["silence", "Robin — Bird", "wind"], top_n=2, window_seconds=3)
    assert [row["label"] for row in rows] == ["Robin — Bird", "wind"]
    assert rows[0]["score"] == 0.9 and rows[0]["peak_window"] == 0 and rows[0]["peak_start_s"] == 0
    assert rows[1]["score"] == 0.4 and rows[1]["peak_window"] == 1 and rows[1]["peak_start_s"] == 3
    assert rows[0]["rank"] == 1 and rows[1]["rank"] == 2
    assert onnx_audio.display_label("Bird_Robin") == "Robin — Bird"


def test_resample_and_wav_roundtrip():
    tone = np.linspace(-0.5, 0.5, 100, dtype=np.float32)
    converted = onnx_audio.resample_mono(tone, 48000, 24000)
    assert 45 <= converted.size <= 55
    same = onnx_audio.resample_mono(tone, 24000, 24000)
    assert np.allclose(same, tone)
    wav = _wav_bytes(tone, 24000)
    back, rate = onnx_audio.read_wav_bytes(wav)
    assert rate == 24000 and back.shape == tone.shape
    assert np.max(np.abs(back - tone)) < 1 / 32768 * 2


def test_classify_uses_mock_session_and_keeps_peak_window(tmp_path):
    entry = _audio_entry()
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "labels.txt").write_text("Silence\nBird_Robin\nWind\n", encoding="utf-8")
    (snapshot / "model.onnx").write_bytes(b"not-a-real-model")

    class FakeSession:
        def run(self, outputs, feeds):
            audio = feeds["audio"]
            assert audio.shape == (1, 8)
            scores = np.zeros((1, 3), dtype=np.float32)
            if float(audio.sum()) > 0:
                scores[0, 1] = 0.8
                scores[0, 0] = 0.1
            else:
                scores[0, 2] = 0.55
                scores[0, 1] = 0.2
            return [scores]

    samples = np.array([1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float32)
    payload = onnx_audio.classify(
        entry, snapshot, _wav_bytes(samples, 8), "clip.wav", top_n=2, session=FakeSession()
    )
    assert payload["scores_shape"] == [2, 3]
    assert payload["windows"] == 2
    assert payload["activation"] == "none"
    assert payload["sample_rate"] == 8
    assert [row["label"] for row in payload["results"]] == ["Robin — Bird", "Wind"]
    assert payload["results"][0]["score"] == 0.8
    assert payload["results"][0]["peak_start_s"] == 0
    assert payload["results"][1]["peak_window"] == 1
    assert payload["results"][1]["peak_start_s"] == 1
    assert payload["results"][0]["raw"] == "Bird_Robin"
    with pytest.raises(onnx_audio.AudioError, match="cqt"):
        onnx_audio.classify(entry | {"preprocessing": "cqt"}, snapshot, _wav_bytes(samples, 8), session=FakeSession())


def _wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _settings(tmp_path: Path) -> Settings:
    return replace(
        Settings.from_env(),
        model_id=DEFAULT_MODEL_ID,
        model_revision=DEFAULT_MODEL_REVISION,
        model_task="image-classification",
        model_backend="timm",
        device="cpu",
        lazy_load=True,
        weights_dir=tmp_path / "weights",
    )


def _write_snapshot(weights: Path, entry: dict) -> Path:
    snap = weights / paths.model_dir_name(entry["hf_id"]) / "snapshots" / entry["revision"]
    snap.mkdir(parents=True)
    (snap / entry["labels_file"]).write_text("Silence\nBird_Robin\nWind\n", encoding="utf-8")
    (snap / entry["onnx_file"]).write_bytes(b"not-a-real-model")
    return snap


def test_classify_route_and_select_refusal(tmp_path, monkeypatch):
    entry = _audio_entry()
    settings = _settings(tmp_path)
    _write_snapshot(settings.weights_dir, entry)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps({"models": [entry]}), encoding="utf-8")
    monkeypatch.setattr(
        "app.detect_capabilities",
        lambda weights: {
            "ram_total_gb": 4.0,
            "disk_free_mb": 20000.0,
            "cuda_available": False,
            "backends": {"timm": True, "transformers": True, "llama_cpp": True, "onnxruntime": True},
        },
    )
    client = create_app(settings, override_env_path=tmp_path / ".env", catalog_file=catalog_path).test_client()
    page = client.get("/").get_data(as_text=True)
    assert "audio-card" in page and "audio-record" in page
    refused = client.post("/api/models/select", json={"id": "tiny-audio"})
    assert refused.status_code == 409 and "audio classifier card" in refused.get_json()["error"]
    listed = client.get("/api/models").get_json()
    row = next(item for item in listed["models"] if item["id"] == "tiny-audio")
    assert row["card"] == "audio" and row["format"] == "onnx" and row["installed"]

    monkeypatch.setattr(onnx_audio, "runtime_status", lambda: (False, onnx_audio.MISSING_RUNTIME))
    missing = client.post(
        "/api/models/tiny-audio/classify-audio",
        data={"audio": (io.BytesIO(_wav_bytes(np.ones(8, dtype=np.float32), 8)), "clip.wav"), "top_n": "5"},
        content_type="multipart/form-data",
    )
    assert missing.status_code == 503 and "onnxruntime" in missing.get_json()["error"]

    monkeypatch.setattr(onnx_audio, "runtime_status", lambda: (True, ""))

    class FakeSession:
        def run(self, outputs, feeds):
            scores = np.zeros((1, 3), dtype=np.float32)
            scores[0, 1] = 0.42
            return [scores]

    monkeypatch.setattr(onnx_audio, "_session_for", lambda path: FakeSession())
    ok = client.post(
        "/api/models/tiny-audio/classify-audio",
        data={"audio": (io.BytesIO(_wav_bytes(np.ones(8, dtype=np.float32), 8)), "clip.wav"), "top_n": "1"},
        content_type="multipart/form-data",
    )
    assert ok.status_code == 200, ok.get_json()
    body = ok.get_json()
    assert body["results"][0]["label"] == "Robin — Bird"
    assert body["results"][0]["score"] == 0.42
    assert body["activation"] == "none"
    assert body["license_note"] == "Test licence."
    assert client.post(
        "/api/models/tiny-audio/classify-audio",
        data={"audio": (io.BytesIO(b"abc"), "clip.wav"), "top_n": "0"},
        content_type="multipart/form-data",
    ).status_code == 400


def test_classify_route_requires_a_download(tmp_path, monkeypatch):
    entry = _audio_entry()
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps({"models": [entry]}), encoding="utf-8")
    monkeypatch.setattr(onnx_audio, "runtime_status", lambda: (True, ""))
    client = create_app(
        _settings(tmp_path), override_env_path=tmp_path / ".env", catalog_file=catalog_path
    ).test_client()
    response = client.post(
        "/api/models/tiny-audio/classify-audio",
        data={"audio": (io.BytesIO(_wav_bytes(np.ones(8, dtype=np.float32), 8)), "clip.wav")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 409 and "Download" in response.get_json()["error"]
    other = {
        "id": "text-model",
        "name": "Text",
        "hf_id": "org/text",
        "revision": "e" * 40,
        "task": "text-generation",
        "backend": "transformers",
    }
    catalog_path.write_text(json.dumps({"models": [other]}), encoding="utf-8")
    # The app already loaded the catalog path; it re-reads the file per request.
    refused = client.post(
        "/api/models/text-model/classify-audio",
        data={"audio": (io.BytesIO(b"RIFF"), "clip.wav")},
        content_type="multipart/form-data",
    )
    assert refused.status_code == 400


@pytest.mark.skipif(os.environ.get("NOCMIG_INTEGRATION") != "1", reason="set NOCMIG_INTEGRATION=1 to download the 25 MB model")
def test_nocmig_real_model(tmp_path):
    """Download the pinned file, check SHA-256, and score a short generated clip."""
    import urllib.error

    from modelwidget.downloads import download_entry

    entry = next(item for item in catalog.load_catalog()["models"] if item["id"] == "nocmig-wildsonic")
    try:
        snapshot, _downloaded = download_entry(entry, tmp_path / "weights")
    except (DownloadError, urllib.error.URLError, OSError) as exc:
        if "sha-256" in str(exc).lower():
            raise
        pytest.skip(f"offline or download failed: {exc}")
    model = (snapshot / entry["onnx_file"]).read_bytes()
    assert len(model) == 25554206
    rate = 24000
    # A 3.5 s chirp: one full window plus a padded tail.
    times = np.arange(int(rate * 3.5), dtype=np.float32) / rate
    chirp = (0.2 * np.sin(2 * np.pi * (800 + 400 * times) * times)).astype(np.float32)
    payload = onnx_audio.classify(entry, snapshot, _wav_bytes(chirp, rate), "chirp.wav", top_n=5)
    assert payload["scores_shape"][1] == 431
    assert payload["scores_shape"][0] == 2
    assert payload["activation"] == "none"
    assert len(payload["results"]) == 5
    print("NOCMIG", payload["scores_shape"], payload["results"])
