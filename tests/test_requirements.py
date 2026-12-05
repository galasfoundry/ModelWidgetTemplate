"""The one install file lists every package the app imports on demand."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from modelwidget.gguf import GGUFTextGenerator
from modelwidget.onnx_audio import MISSING_RUNTIME, MISSING_SOUNDFILE

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"

# Import name -> distribution name on PyPI. These are imported inside a
# function or a try/except, or the app tells the owner to install them.
LAZY_PACKAGES = {
    "huggingface_hub": "huggingface-hub",
    "llama_cpp": "llama-cpp-python",
    "numpy": "numpy",
    "onnxruntime": "onnxruntime",
    "psutil": "psutil",
    "safetensors": "safetensors",
    "scipy": "scipy",
    "soundfile": "soundfile",
    "timm": "timm",
    "tokenizers": "tokenizers",
    "transformers": "transformers",
    "yt_dlp": "yt-dlp",
}


def _requirement_names(text: str) -> set[str]:
    names = set()
    for line in text.splitlines():
        body = line.split("#", 1)[0].strip()
        if not body or body.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[]", body, maxsplit=1)[0].strip().lower()
        if name:
            names.add(name)
    return names


def test_lazy_imports_are_listed_in_requirements():
    names = _requirement_names(REQUIREMENTS.read_text(encoding="utf-8"))
    missing = [dist for dist in LAZY_PACKAGES.values() if dist not in names]
    assert missing == []


def test_requirement_pins_are_ranges_with_windows_wheels_in_mind():
    text = REQUIREMENTS.read_text(encoding="utf-8")
    assert "https://abetlen.github.io/llama-cpp-python/whl/cpu" in text
    assert "--only-binary=llama-cpp-python" in text
    for line in text.splitlines():
        body = line.split("#", 1)[0].strip()
        if not body or body.startswith("-") or body.startswith("#"):
            continue
        assert "==" not in body, body
        assert ">=" in body or "~=" in body, body


def test_install_hints_use_the_requirements_file():
    command = "pip install -r requirements.txt"
    assert command in MISSING_RUNTIME
    assert "pip install onnxruntime" not in MISSING_RUNTIME
    assert command in MISSING_SOUNDFILE
    assert "pip install soundfile" not in MISSING_SOUNDFILE
    audio = (ROOT / "static" / "js" / "audio.js").read_text(encoding="utf-8")
    assert command in audio
    assert "requirements-optional.txt" not in audio


def test_gguf_missing_backend_points_at_requirements(monkeypatch):
    monkeypatch.setattr("modelwidget.gguf.available", lambda: False)
    with pytest.raises(RuntimeError, match=r"pip install -r requirements\.txt"):
        GGUFTextGenerator(ROOT / "missing.gguf")
