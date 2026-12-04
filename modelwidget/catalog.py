"""Offline model catalog and the model picker's select / install / switch path.

The catalog is a small JSON file (``config/models_catalog.json`` by default,
``MODELS_CATALOG_PATH`` to override). Each entry maps onto the four existing
settings: ``hf_id`` -> ``MODEL_ID``, ``revision`` -> ``MODEL_REVISION``,
``task`` -> ``MODEL_TASK`` and ``backend`` -> ``MODEL_BACKEND``.

Selecting a model:

1. checks the entry against this machine (RAM, disk, backend, adapter),
2. reuses the exact pinned snapshot when it is already on disk, otherwise
   downloads it with the same ``paths.download_weights`` call that
   ``install_weights.py`` uses,
3. loads a new :class:`ModelService` from that snapshot,
4. writes the four ``MODEL_*`` keys to ``config/.env`` so the next start
   uses the same model. Other lines in that file are kept.

Nothing is written unless the install and the load both succeed, so a bad
catalog entry leaves the running model alone.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import paths
from modelwidget.adapters.base import get_adapter_class
from modelwidget.settings import Settings

CATALOG_PATH = paths.PROJECT_ROOT / "config" / "models_catalog.json"
OVERRIDE_ENV_PATH = paths.PROJECT_ROOT / "config" / ".env"

REQUIRED_FIELDS = ("id", "name", "hf_id", "revision", "task", "backend")
# "available": download and activate from the picker.
# "downloadable": download any time; activate only when its backend is
#   installed (GGUF models need the optional llama-cpp-python).
# "planned": listed for the roadmap only; never downloaded or activated.
STATUSES = ("available", "downloadable", "planned")
CATEGORIES = ("vision", "text", "llm", "audio", "other")
# How the weights are packaged. Missing format is inferred so older catalogs
# and user picks keep working: a gguf_file means gguf, an onnx file means onnx,
# and everything else is a Hugging Face snapshot ("hf").
FORMATS = ("gguf", "onnx", "hf")
# Audio-card models the app can feed directly. Other preprocessing values
# (for example "cqt") are stored on the entry and refused at run time.
RAW_WAVEFORM = ("raw-waveform", "waveform", "raw")
SETTING_KEYS = {
    "MODEL_ID": "hf_id",
    "MODEL_REVISION": "revision",
    "MODEL_TASK": "task",
    "MODEL_BACKEND": "backend",
    # Single-file models (GGUF). Written empty for whole-snapshot models.
    "MODEL_FILE": "gguf_file",
}
# On a machine with this much RAM or less, big language models get a warning.
SMALL_MACHINE_GB = 4.5
BIG_LLM_MB = 700
# A machine sold as "2 GB" reports a little under 2 GiB, so allow 10%.
RAM_TOLERANCE = 0.9
# Leave room for the download, the cache metadata, and anything else.
DISK_HEADROOM = 2.0


class SelectionError(Exception):
    """A selection that could not be applied. ``status`` is the HTTP code."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def catalog_path() -> Path:
    return paths.resolve_path("MODELS_CATALOG_PATH", CATALOG_PATH)


def load_catalog(path: Path | None = None) -> dict:
    """Read the catalog. Malformed entries go to ``invalid`` instead of failing."""
    path = Path(path) if path is not None else catalog_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SelectionError(f"Model catalog not found at {path}.", 500) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError(f"Could not read the model catalog at {path}: {exc}", 500) from exc
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise SelectionError(f"Model catalog at {path} has no 'models' list.", 500)
    models: list[dict] = []
    planned: list[dict] = []
    invalid: list[dict] = []
    seen: set[str] = set()
    for index, entry in enumerate(data["models"]):
        missing = [
            key
            for key in REQUIRED_FIELDS
            if not isinstance(entry, dict) or not str(entry.get(key) or "").strip()
        ]
        if missing:
            invalid.append({"index": index, "error": f"missing {', '.join(missing)}"})
            continue
        if entry["id"] in seen:
            invalid.append({"index": index, "error": f"duplicate id {entry['id']!r}"})
            continue
        status = entry.get("status", "available")
        if status not in STATUSES:
            invalid.append({"index": index, "error": f"unknown status {status!r}"})
            continue
        fmt = entry_format(entry)
        if fmt not in FORMATS:
            invalid.append({"index": index, "error": f"unknown format {fmt!r}"})
            continue
        seen.add(entry["id"])
        item = annotate_entry(entry)
        (planned if status == "planned" else models).append(item)
    # User-added picks live beside the curated catalog (models_user.json) and
    # are never written back into this file.
    user_file = path.with_name("models_user.json")
    from modelwidget.discover import load_user_models

    for entry in load_user_models(user_file):
        if entry["id"] in seen:
            invalid.append({"id": entry["id"], "error": "user id collides with the curated catalog"})
            continue
        fmt = entry_format(entry)
        if fmt not in FORMATS:
            invalid.append({"id": entry["id"], "error": f"unknown format {fmt!r}"})
            continue
        seen.add(entry["id"])
        item = annotate_entry(entry)
        (planned if item.get("status") == "planned" else models).append(item)
    return {
        "version": data.get("version"),
        "description": data.get("description", ""),
        "path": str(path),
        "user_path": str(user_file),
        "models": models,
        "planned": planned,
        "invalid": invalid,
    }


def installed_snapshot(
    repo_id: str,
    revision: str,
    weights_dir: Path,
    filename: str | None = None,
    filenames: list[str] | None = None,
) -> Path | None:
    """The exact pinned snapshot on disk, or None. Never downloads.

    ``weights/`` is checked first, then the Hugging Face hub cache, the same
    pools ``paths.find_local_snapshot`` searches. Unlike that function, a
    different revision of the same repo does not count. With ``filename``
    (a GGUF file) or ``filenames`` (an ONNX file plus its labels) the snapshot
    only counts when every one of those files is in it.
    """
    needed: list[str] = []
    if filename:
        needed.append(filename)
    for name in filenames or []:
        if name and name not in needed:
            needed.append(name)
    for root in (Path(weights_dir), paths.huggingface_hub_dir()):
        names = {revision}
        ref = paths._read_ref(root, repo_id, revision)
        if ref:
            names.add(ref)
        if needed:
            for name in names:
                snapshot = root / paths.model_dir_name(repo_id) / "snapshots" / name
                if all((snapshot / item).is_file() for item in needed):
                    return snapshot.resolve()
            continue
        for snapshot in paths._snapshot_dirs(root, repo_id):
            if snapshot.name in names:
                return snapshot.resolve()
    return None


def entry_format(entry: dict) -> str:
    """``gguf``, ``onnx`` or ``hf``. A missing field is inferred."""
    raw = str(entry.get("format") or "").strip().lower()
    if raw:
        return raw
    if str(entry.get("gguf_file") or "").strip():
        return "gguf"
    if str(entry.get("onnx_file") or "").strip() or str(entry.get("backend") or "").strip() == "onnxruntime":
        return "onnx"
    return "hf"


def entry_kind(entry: dict) -> str:
    """What the model is for: ``chat``, ``audio-classification``, and so on.

    GGUF chat models keep ``task`` ``text-generation`` (that is the adapter
    name). Their kind is ``chat``. Other entries default kind to their task.
    """
    raw = str(entry.get("kind") or "").strip().lower()
    if raw:
        return raw
    if entry_format(entry) == "gguf" and str(entry.get("task") or "") == "text-generation":
        return "chat"
    return str(entry.get("task") or "").strip()


def annotate_entry(entry: dict) -> dict:
    """Copy of ``entry`` with ``format`` and ``kind`` filled in."""
    item = dict(entry)
    item["format"] = entry_format(entry)
    item["kind"] = entry_kind(entry)
    return item


def is_audio_card(entry: dict) -> bool:
    """ONNX audio classifiers that run from the Models page card, not ModelService."""
    return entry_format(entry) == "onnx" and entry_kind(entry) == "audio-classification"


def preprocessing_of(entry: dict) -> str:
    """How to turn a clip into model input. Default is a raw waveform."""
    raw = str(entry.get("preprocessing") or "raw-waveform").strip().lower()
    return raw or "raw-waveform"


def audio_spec(entry: dict) -> dict:
    """Sample rate, window length and score activation for an ONNX audio entry."""
    rate = _int(entry.get("input_sample_rate"))
    length = _int(entry.get("input_length"))
    seconds = _number(entry.get("input_seconds"))
    if length <= 0 and rate > 0 and seconds:
        length = int(round(seconds * rate))
    if not seconds and rate > 0 and length > 0:
        seconds = length / rate
    return {
        "sample_rate": rate,
        "length": length,
        "seconds": float(seconds or 0.0),
        "input_name": str(entry.get("input_name") or "audio"),
        "output_name": str(entry.get("output_name") or "scores"),
        "activation": str(entry.get("score_activation") or "none").strip().lower() or "none",
        "preprocessing": preprocessing_of(entry),
    }


def local_model_files(entry: dict) -> list[str]:
    """Files that must be on disk before a single-file model counts as installed.

    Empty for a whole Hugging Face snapshot. GGUF is the one ``gguf_file``.
    ONNX is the model file plus its labels file when one is named.
    """
    gguf = str(entry.get("gguf_file") or "").strip()
    if gguf:
        return [gguf]
    if entry_format(entry) == "onnx":
        names: list[str] = []
        for key in ("onnx_file", "labels_file"):
            name = str(entry.get(key) or "").strip()
            if name and name not in names:
                names.append(name)
        return names
    return []


def files_to_fetch(entry: dict) -> list[str] | None:
    """Filenames to download, or None when the whole snapshot is fetched.

    GGUF and ONNX entries download only the files they run, never the rest
    of the repo. The same list is what :func:`entry_snapshot` looks for.
    """
    files = local_model_files(entry)
    if entry_format(entry) in {"gguf", "onnx"} or entry.get("gguf_file"):
        return files
    return None


def entry_snapshot(entry: dict, weights_dir: Path) -> Path | None:
    files = local_model_files(entry)
    if files:
        return installed_snapshot(
            entry["hf_id"], entry["revision"], weights_dir, filenames=files
        )
    return installed_snapshot(entry["hf_id"], entry["revision"], weights_dir)


def evaluate(entry: dict, caps: dict, weights_dir: Path) -> dict:
    """Return the entry plus ``compatible``, ``reasons`` and ``installed``."""
    reasons: list[str] = []
    warnings: list[str] = []
    snapshot = entry_snapshot(entry, weights_dir)

    min_ram = _number(entry.get("min_ram_gb"))
    total_ram = caps.get("ram_total_gb")
    if min_ram is not None and total_ram is not None and total_ram < min_ram * RAM_TOLERANCE:
        reasons.append(f"needs {min_ram:g} GB RAM, this machine has {total_ram:.1f} GB")

    size_mb = _number(entry.get("approx_size_mb"))
    free_mb = caps.get("disk_free_mb")
    if snapshot is None and size_mb is not None and free_mb is not None:
        if free_mb < size_mb * DISK_HEADROOM:
            reasons.append(f"needs about {size_mb:g} MB free disk, {free_mb:.0f} MB free")

    # RAM and disk limits stop downloads too; a missing backend only stops activation.
    download_blockers = list(reasons)
    status = entry.get("status", "available")
    if status == "planned":
        download_blockers.append("planned: not downloadable yet")
    gguf_name = str(entry.get("gguf_file") or "")
    if gguf_name:
        # Lazy import: discover imports this module.
        from modelwidget.discover import is_sidecar_gguf

        if is_sidecar_gguf(gguf_name):
            note = (
                "this file is a drafter or projector beside the model, not a chat model "
                "the app can run"
            )
            reasons.append(note)
            download_blockers.append(note)

    backend = entry["backend"]
    if caps.get("backends", {}).get(backend) is False:
        package = PIP_NAMES.get(backend, backend)
        reasons.append(f"backend {backend!r} is not installed (pip install {package}); downloading still works")
    # ONNX audio models run from the page card. They are not a ModelService
    # adapter, and selecting one must not replace the picture or chat model.
    if is_audio_card(entry):
        prep = preprocessing_of(entry)
        if prep not in RAW_WAVEFORM:
            reasons.append(
                f"preprocessing {prep!r} is stored for a future model; "
                "this card only feeds a raw waveform"
            )
    else:
        try:
            get_adapter_class(entry["task"], backend)
        except ValueError:
            reasons.append(f"no adapter for {entry['task']} via {backend}")
    if status == "planned":
        reasons.append("planned: not supported yet")

    if (
        category_of(entry) == "llm"
        and size_mb is not None
        and size_mb >= BIG_LLM_MB
        and total_ram is not None
        and total_ram <= SMALL_MACHINE_GB
    ):
        warnings.append(
            f"about {size_mb:g} MB on a {total_ram:.1f} GB machine: close other apps before using it"
        )

    result = annotate_entry(entry)
    result["category"] = category_of(entry)
    result["downloadable"] = not download_blockers
    result["warnings"] = warnings
    result["compatible"] = not reasons
    result["reasons"] = reasons
    result["installed"] = snapshot is not None
    result["snapshot"] = None if snapshot is None else str(snapshot)
    if is_audio_card(entry):
        result["card"] = "audio"
    return result


def _number(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _int(value) -> int:
    number = _number(value)
    if number is None:
        return 0
    return int(number)


PIP_NAMES = {"llama_cpp": "llama-cpp-python", "onnxruntime": "onnxruntime"}


def category_of(entry: dict) -> str:
    """The entry's category, or one inferred from its task for older catalogs."""
    category = entry.get("category")
    if category in CATEGORIES:
        return category
    task = str(entry.get("task", ""))
    if task.startswith("image"):
        return "vision"
    if task == "text-generation":
        return "llm"
    if task.startswith("text"):
        return "text"
    if task.startswith("audio"):
        return "audio"
    return "other"


def is_active(entry: dict, settings: Settings) -> bool:
    return (
        entry["hf_id"] == settings.model_id
        and entry["revision"] == settings.model_revision
        and entry["task"] == settings.model_task
        and entry["backend"] == settings.model_backend
        and (entry.get("gguf_file") or "") == (getattr(settings, "model_file", "") or "")
    )


def settings_for(entry: dict, base: Settings) -> Settings:
    return replace(
        base,
        model_id=entry["hf_id"],
        model_revision=entry["revision"],
        model_task=entry["task"],
        model_backend=entry["backend"],
        model_file=entry.get("gguf_file") or "",
    )


def install(entry: dict, weights_dir: Path) -> tuple[Path, bool]:
    """Return (snapshot, downloaded). Downloads only when the pinned snapshot is missing."""
    found = entry_snapshot(entry, weights_dir)
    if found is not None:
        return found, False
    try:
        if files_to_fetch(entry) is not None:
            from modelwidget.downloads import download_entry

            snapshot, _ = download_entry(entry, weights_dir)
        else:
            snapshot = paths.download_weights(entry["hf_id"], entry["revision"], weights_dir)
    except Exception as exc:
        raise SelectionError(
            f"{entry['name']} is not on this machine yet and could not be downloaded. "
            f"Connect to the internet once, or copy its snapshot into weights/. ({exc})",
            502,
        ) from exc
    return snapshot, True


def write_override(values: dict[str, str], env_path: Path | None = None) -> Path:
    """Set keys in ``config/.env``, keeping every other line as it was."""
    path = Path(env_path) if env_path is not None else OVERRIDE_ENV_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if path.is_file():
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    else:
        lines = [
            "# Written by the model picker. Edit freely; other keys are kept.",
            "# Shell exports still win over this file.",
        ]
    pending = dict(values)
    pattern = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
    out: list[str] = []
    for line in lines:
        match = pattern.match(line)
        if match and match.group(1) in values:
            key = match.group(1)
            if key in pending:
                out.append(f"{key}={pending.pop(key)}")
            # A later duplicate of the same key is dropped so the file has one value.
            continue
        out.append(line)
    for key, value in pending.items():
        out.append(f"{key}={value}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def shell_overrides() -> list[str]:
    """MODEL_* keys exported in the shell, which beat config/.env on restart."""
    return sorted(key for key in SETTING_KEYS if key in paths.SHELL_ENV_KEYS)
