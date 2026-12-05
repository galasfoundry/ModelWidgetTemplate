"""ONNX audio classifiers that run on CPU beside the GGUF chat models.

The Models page card calls :func:`classify`. Nothing in this module imports
``onnxruntime`` until a clip is actually scored, so the app still starts and
GGUF chat still works when that package is missing.

A catalog entry describes the clip the graph expects (``input_sample_rate``,
``input_length``), the label file, how to prepare the audio
(``preprocessing``), and whether the scores are already probabilities
(``score_activation``). ``raw-waveform`` models are fed mono audio. Anything
else (for example a model that wants CQT features) is refused with a clear
message rather than a wrong guess.

Windows are non-overlapping. The last one is padded with silence. Scores are
combined by taking the maximum of each label, and the reply names the window
where that maximum happened.
"""

from __future__ import annotations

import io
import threading
import wave
from pathlib import Path

import numpy as np

from modelwidget.catalog import audio_spec, is_audio_card, preprocessing_of

MISSING_RUNTIME = (
    "onnxruntime is not installed, so this audio model cannot run yet. "
    "The app still starts, and GGUF chat models still work. "
    "Install every package with: pip install -r requirements.txt"
)

MISSING_SOUNDFILE = (
    "That file is not a WAV. WAV always works. FLAC and Ogg need soundfile. "
    "Install every package with: pip install -r requirements.txt. "
    "The page can also play mp3, ogg and flac in the browser and send a WAV."
)

_RAW = {"raw-waveform", "waveform", "raw"}
_LOCK = threading.Lock()
_SESSION: dict[str, object] = {"key": None, "session": None}


class AudioError(Exception):
    """A clip or catalog entry this card cannot score. The message is for people."""


def runtime_status() -> tuple[bool, str]:
    """Whether the CPU ONNX runtime can be imported."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False, MISSING_RUNTIME
    return True, ""


def display_label(line: str) -> str:
    """Turn ``Genus species_Common name`` into ``Common name — Genus species``."""
    text = line.strip()
    if "_" not in text:
        return text
    scientific, common = text.split("_", 1)
    scientific, common = scientific.strip(), common.strip()
    if scientific and common:
        return f"{common} — {scientific}"
    return text


def load_labels(path: Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [display_label(line) for line in lines if line.strip()]


def load_raw_labels(path: Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def split_windows(samples: np.ndarray, window: int) -> np.ndarray:
    """Non-overlapping windows of ``window`` samples. The last one is zero-padded.

    Returns an array of shape ``(n_windows, window)`` and dtype float32.
    """
    if window < 1:
        raise AudioError("This model has no input length in the catalog.")
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise AudioError("That clip is empty.")
    count = int(np.ceil(audio.size / window))
    padded = np.zeros(count * window, dtype=np.float32)
    padded[: audio.size] = audio
    return padded.reshape(count, window)


def apply_activation(scores: np.ndarray, mode: str) -> np.ndarray:
    """Map raw model outputs to the scores shown on the card.

    ``none`` leaves the values alone. Use that when the graph already emits
    probabilities. ``sigmoid`` is for logits. ``softmax`` is for a single
    exclusive class.
    """
    values = np.asarray(scores, dtype=np.float32)
    name = (mode or "none").strip().lower()
    if name in {"none", "identity", "probability", "probabilities"}:
        return values
    if name == "sigmoid":
        clipped = np.clip(values, -60.0, 60.0)
        return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)
    if name == "softmax":
        shifted = values - values.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)
    raise AudioError(f"Unknown score_activation {mode!r}. Use none, sigmoid, or softmax.")


def top_labels(
    window_scores: np.ndarray,
    labels: list[str],
    top_n: int,
    window_seconds: float,
) -> list[dict]:
    """Max score of each label across windows, highest first.

    ``window_scores`` has shape ``(n_windows, n_labels)``. Each row includes
    the window index and start time where that label peaked.
    """
    scores = np.asarray(window_scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise AudioError("The model did not return a score for each label.")
    n_windows, n_labels = scores.shape
    names = list(labels)
    if len(names) < n_labels:
        names.extend(f"class_{index}" for index in range(len(names), n_labels))
    peaks = scores.max(axis=0)
    which = scores.argmax(axis=0)
    count = max(1, min(int(top_n), n_labels))
    order = np.argsort(-peaks)[:count]
    rows: list[dict] = []
    for rank, index in enumerate(order, start=1):
        window = int(which[index])
        rows.append(
            {
                "label": names[int(index)],
                "score": round(float(peaks[index]), 4),
                "rank": rank,
                "peak_window": window,
                "peak_start_s": round(window * float(window_seconds), 3),
            }
        )
    return rows


def resample_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample mono audio to ``dst_rate``.

    Uses ``scipy.signal.resample_poly``. scipy is installed with
    ``pip install -r requirements.txt``. If that import fails, a linear
    interpolator is used instead.
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate or audio.size == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    if src_rate < 1 or dst_rate < 1:
        raise AudioError("Could not read the sample rate of that clip.")
    try:
        from math import gcd

        from scipy.signal import resample_poly

        divisor = gcd(int(src_rate), int(dst_rate))
        converted = resample_poly(audio, int(dst_rate) // divisor, int(src_rate) // divisor)
        return np.ascontiguousarray(converted, dtype=np.float32)
    except ImportError:
        pass
    duration = audio.size / float(src_rate)
    count = max(1, int(round(duration * dst_rate)))
    if audio.size == 1:
        return np.full(count, float(audio[0]), dtype=np.float32)
    old_x = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    new_x = np.linspace(0.0, 1.0, num=count, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def _wav_audio_format(data: bytes) -> int | None:
    """PCM is 1, IEEE float is 3. None when the header has no fmt chunk."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    index = 12
    while index + 8 <= len(data):
        chunk = data[index : index + 4]
        size = int.from_bytes(data[index + 4 : index + 8], "little")
        if chunk == b"fmt " and index + 10 <= len(data):
            return int.from_bytes(data[index + 8 : index + 10], "little")
        index += 8 + size + (size % 2)
    return None


def read_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Read a WAV byte string to mono float32 in about -1..1, plus the sample rate."""
    if not data:
        raise AudioError("That clip is empty.")
    fmt = _wav_audio_format(data)
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioError("Could not read that WAV file.") from exc
    if channels < 1 or rate < 1 or not frames:
        raise AudioError("That WAV file has no audio.")
    if fmt == 3 and width == 4:
        pcm = np.frombuffer(frames, dtype="<f4").astype(np.float32)
    elif width == 1:
        pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        values = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        pcm = values.astype(np.float32) / 8388608.0
    elif width == 4 and fmt != 3:
        pcm = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudioError("That WAV encoding is not supported. Export 16-bit PCM WAV.")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32), int(rate)


def read_audio_bytes(data: bytes, filename: str = "") -> tuple[np.ndarray, int]:
    """Read an uploaded clip. WAV always works. FLAC and Ogg need soundfile."""
    name = (filename or "").lower()
    is_wav = name.endswith(".wav") or name.endswith(".wave") or data[:4] == b"RIFF"
    if is_wav:
        return read_wav_bytes(data)
    try:
        import soundfile as sf
    except ImportError as exc:
        raise AudioError(MISSING_SOUNDFILE) from exc
    try:
        audio, rate = sf.read(io.BytesIO(data), always_2d=True, dtype="float32")
    except Exception as exc:
        raise AudioError(
            "Could not read that audio file. Use WAV, or a format this machine's "
            "soundfile build can open (usually FLAC and Ogg)."
        ) from exc
    mono = np.asarray(audio, dtype=np.float32).mean(axis=1)
    return np.ascontiguousarray(mono, dtype=np.float32), int(rate)


def _session_for(model_path: Path):
    ok, message = runtime_status()
    if not ok:
        raise AudioError(message)
    import onnxruntime as ort

    key = str(Path(model_path).resolve())
    cached = _SESSION.get("session")
    if _SESSION.get("key") == key and cached is not None:
        return cached
    options = ort.SessionOptions()
    # A 4 GB laptop stays usable if one clip does not take every core.
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        key, sess_options=options, providers=["CPUExecutionProvider"]
    )
    _SESSION["key"] = key
    _SESSION["session"] = session
    return session


def run_windows(session, windows: np.ndarray, input_name: str, output_name: str) -> np.ndarray:
    """Score each window on its own so a long clip does not build a huge batch."""
    rows: list[np.ndarray] = []
    names = {item.name for item in session.get_inputs()} if hasattr(session, "get_inputs") else {input_name}
    if input_name not in names and names:
        input_name = next(iter(names))
    for window in windows:
        batch = np.ascontiguousarray(window, dtype=np.float32).reshape(1, -1)
        try:
            outputs = session.run([output_name], {input_name: batch})
        except Exception:
            # Some sessions want the output name omitted and return every head.
            outputs = session.run(None, {input_name: batch})
        rows.append(np.asarray(outputs[0], dtype=np.float32).reshape(-1))
    return np.stack(rows, axis=0)


def classify(
    entry: dict,
    snapshot: Path,
    data: bytes,
    filename: str = "clip.wav",
    *,
    top_n: int = 5,
    session=None,
) -> dict:
    """Score one clip with the catalog entry's ONNX file. Returns JSON-ready fields."""
    if not is_audio_card(entry):
        raise AudioError("This model is not an ONNX audio classifier.")
    prep = preprocessing_of(entry)
    if prep not in _RAW:
        raise AudioError(
            f"This model needs {prep!r} input. The card only feeds a raw waveform "
            "(mono audio at the catalog sample rate). Add that preprocessing before using it."
        )
    spec = audio_spec(entry)
    if spec["sample_rate"] < 1 or spec["length"] < 1:
        raise AudioError("This catalog entry needs input_sample_rate and input_length.")
    from modelwidget.downloads import verify_entry_hash

    verify_entry_hash(entry, Path(snapshot))
    labels_name = str(entry.get("labels_file") or "").strip()
    if not labels_name:
        raise AudioError("This catalog entry has no labels_file.")
    labels_path = Path(snapshot) / labels_name
    if not labels_path.is_file():
        raise AudioError(f"Labels file {labels_name} is not in the downloaded model.")
    raw_labels = load_raw_labels(labels_path)
    labels = [display_label(line) for line in raw_labels]
    samples, rate = read_audio_bytes(data, filename)
    samples = resample_mono(samples, rate, spec["sample_rate"])
    windows = split_windows(samples, spec["length"])
    model_name = str(entry.get("onnx_file") or "").strip()
    model_path = Path(snapshot) / model_name
    if session is None:
        if not model_path.is_file():
            raise AudioError(f"{model_name} is not in the downloaded model.")
        session = _session_for(model_path)
    with _LOCK:
        raw_scores = run_windows(session, windows, spec["input_name"], spec["output_name"])
    activated = apply_activation(raw_scores, spec["activation"])
    count = max(1, int(top_n))
    rows = top_labels(activated, labels, count, spec["seconds"] or (spec["length"] / spec["sample_rate"]))
    warnings: list[str] = []
    if labels and activated.shape[1] != len(labels):
        warnings.append(
            f"labels.txt has {len(labels)} lines and the model returned {activated.shape[1]} scores."
        )
    for row, index in zip(
        rows,
        np.argsort(-activated.max(axis=0))[: len(rows)],
    ):
        if int(index) < len(raw_labels):
            row["raw"] = raw_labels[int(index)]
    return {
        "id": entry.get("id"),
        "name": entry.get("name"),
        "task": entry.get("task"),
        "kind": entry.get("kind") or "audio-classification",
        "format": "onnx",
        "top_n": len(rows),
        "windows": int(windows.shape[0]),
        "duration_s": round(float(samples.size) / float(spec["sample_rate"]), 3),
        "sample_rate": spec["sample_rate"],
        "window_seconds": spec["seconds"] or round(spec["length"] / spec["sample_rate"], 3),
        "activation": spec["activation"],
        "scores_shape": [int(activated.shape[0]), int(activated.shape[1])],
        "preprocessing": prep,
        "results": rows,
        "warnings": warnings,
    }
