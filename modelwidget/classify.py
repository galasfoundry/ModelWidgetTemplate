"""Weight format, modality, and where a discovered model can run.

Search rows use the same idea as the catalog: a ``format`` (how the weights
are packaged) and a ``kind`` (what the model is for). The catalog's kinds
stay ``chat`` and ``audio-classification`` for models this app already runs.
A search row's kind is the modality of the Hub ``pipeline_tag`` (or of an
OpenRouter model's inputs): ``text``, ``vision-language``, ``audio``,
``vision``, or ``omni``.

Nothing in here guesses a size from the repo name. Parameter counts come
from ``safetensors.total``. File sizes come from a chosen GGUF file or from
``usedStorage``. If the API did not send a number, the field stays empty.

Routes
------
``local``
    A single GGUF file at or under ``LOCAL_GGUF_MAX_MB``. That constant is
    for a laptop with about 4 GB of RAM. The running estimate used elsewhere
    in discovery is ``file_MB × 1.5 + 700``. At 1,000 MB that is about
    2,200 MB, under 70% of 4 GB (the line where a file is marked "won't fit",
    about 2,867 MB) and only a little over half of 4 GB. Gemma 270M Q4
    (about 241 MB) and Llama 3.2 1B Q4 (about 770 MB) are under it. A 3B Q4
    file around 2 GB is not.

``notebook``
    safetensors or ONNX that can be loaded with transformers on a free
    Kaggle or Colab T4 (16 GB). When the Hub publishes ``safetensors.total``,
    that count is the test: at or under ``NOTEBOOK_MAX_PARAMS`` (4 billion).
    Four billion parameters is about 8 GB in float16, which leaves room on
    16 GB for a vision tower and the cache. The notebook snippet casts to
    float16. ``usedStorage`` is only the test when there is no parameter
    count (typical of an ONNX-only repo), and it must be at or under
    ``NOTEBOOK_MAX_MB`` (8 GB). ``usedStorage`` is the whole repo, so a
    parameter count wins when both exist.

``hosted``
    Shown as "hosted API". Anything bigger, MLX (Apple silicon, not this
    Windows laptop and not a T4 notebook), or no GGUF / safetensors / ONNX
    weights. OpenRouter rows are always this route. ``format`` is
    ``API-only`` when that listing has no open weights.
"""

from __future__ import annotations

from pathlib import Path

LOCAL_GGUF_MAX_MB = 1000
NOTEBOOK_MAX_PARAMS = 4_000_000_000
NOTEBOOK_MAX_MB = 8 * 1024

FORMAT_FILTERS = ("any", "gguf", "safetensors", "onnx", "mlx")
PIPELINE_FILTERS = (
    "any",
    "text-generation",
    "image-text-to-text",
    "any-to-any",
    "audio-text-to-text",
    "video-text-to-text",
)

ROUTE_LABELS = {
    "local": "local",
    "notebook": "notebook",
    "hosted": "hosted API",
}

_PIPELINE_KIND = {
    "text-generation": "text",
    "text2text-generation": "text",
    "conversational": "text",
    "image-text-to-text": "vision-language",
    "visual-question-answering": "vision-language",
    "image-to-text": "vision-language",
    "document-question-answering": "vision-language",
    "video-text-to-text": "vision-language",
    "audio-text-to-text": "audio",
    "automatic-speech-recognition": "audio",
    "text-to-speech": "audio",
    "text-to-audio": "audio",
    "audio-classification": "audio",
    "any-to-any": "omni",
    "image-classification": "vision",
}

_MODALITY_LABEL = {
    "text": "text",
    "image": "image",
    "video": "video",
    "audio": "audio",
    # OpenRouter reports a PDF upload as the "file" input modality.
    "file": "PDF",
}

_VLM_PIPELINES = {
    "image-text-to-text",
    "video-text-to-text",
    "any-to-any",
    "visual-question-answering",
    "document-question-answering",
}


def kind_from_pipeline(pipeline: str | None) -> str:
    """Modality for a Hub pipeline tag. Unknown tags stay blank."""
    return _PIPELINE_KIND.get((pipeline or "").strip().lower(), "")


def kind_from_modalities(inputs: list | None) -> str:
    """Modality for an OpenRouter input list. Blank when the list is empty."""
    mods = {str(item).lower() for item in (inputs or [])}
    vision = bool(mods & {"image", "video"})
    audio = "audio" in mods
    if vision and audio:
        return "omni"
    if vision:
        return "vision-language"
    if audio:
        return "audio"
    if "text" in mods or "file" in mods:
        return "text"
    return ""


def modality_label(inputs: list | None, outputs: list | None) -> str:
    """``text, image, PDF in, text out``. Empty when the API sent no list."""
    inn = [_MODALITY_LABEL.get(str(item).lower(), str(item)) for item in (inputs or [])]
    out = [_MODALITY_LABEL.get(str(item).lower(), str(item)) for item in (outputs or [])]
    if not inn and not out:
        return ""
    left = ", ".join(inn) if inn else "unspecified"
    right = ", ".join(out) if out else "unspecified"
    return f"{left} in, {right} out"


def pipeline_matches(wanted: str | None, pipeline_tag: str | None, inputs: list | None = None) -> bool:
    """True when a row belongs in the pipeline filter the user picked."""
    choice = (wanted or "any").strip().lower()
    if choice in {"", "any"}:
        return True
    tag = (pipeline_tag or "").strip().lower()
    if tag and tag == choice:
        return True
    mods = {str(item).lower() for item in (inputs or [])}
    if not mods:
        return False
    if choice == "text-generation":
        return "text" in mods and not (mods & {"image", "video", "audio"})
    if choice == "image-text-to-text":
        return "image" in mods
    if choice == "video-text-to-text":
        return "video" in mods
    if choice == "audio-text-to-text":
        return "audio" in mods
    if choice == "any-to-any":
        return kind_from_modalities(list(mods)) == "omni"
    return False


def sibling_names(siblings) -> list[str]:
    names: list[str] = []
    for sib in siblings or []:
        if isinstance(sib, str):
            names.append(sib)
        elif isinstance(sib, dict):
            names.append(str(sib.get("rfilename") or sib.get("path") or sib.get("name") or ""))
    return [name for name in names if name]


def published_parameters(safetensors) -> int | None:
    """``safetensors.total`` when the Hub sent a positive number."""
    if not isinstance(safetensors, dict):
        return None
    total = safetensors.get("total")
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return None
    if total <= 0:
        return None
    return int(total)


def published_storage_bytes(detail: dict | None) -> int | None:
    """``usedStorage`` (whole repo, bytes) when the Hub sent it."""
    if not isinstance(detail, dict):
        return None
    used = detail.get("usedStorage")
    if isinstance(used, bool) or not isinstance(used, (int, float)):
        return None
    if used <= 0:
        return None
    return int(used)


def parameter_label(count: int | None) -> str:
    if count is None:
        return ""
    return f"{count:,} parameters"


def storage_label(size_bytes: int | None) -> str:
    """Whole-repo size. Decimal TB so a 1.56e12 byte repo reads as 1.56 TB."""
    if size_bytes is None:
        return ""
    if size_bytes >= 1_000_000_000_000:
        tb = size_bytes / 1_000_000_000_000
        return f"{size_bytes:,} bytes ({tb:.2f} TB) on the Hub"
    if size_bytes >= 1_000_000_000:
        gb = size_bytes / 1_000_000_000
        return f"{size_bytes:,} bytes ({gb:.1f} GB) on the Hub"
    mb = size_bytes / (1024 * 1024)
    return f"{mb:.0f} MB on the Hub"


def weight_signals(tags, library: str | None, siblings, safetensors) -> set[str]:
    """Which of gguf, safetensors, onnx, mlx this repo actually publishes."""
    found: set[str] = set()
    tagset = {str(tag).lower() for tag in (tags or [])}
    lib = (library or "").strip().lower()
    suffixes = {Path(name).suffix.lower() for name in sibling_names(siblings)}
    if "gguf" in tagset or lib == "gguf" or ".gguf" in suffixes:
        found.add("gguf")
    if "onnx" in tagset or lib in {"onnx", "onnxruntime"} or ".onnx" in suffixes:
        found.add("onnx")
    if "mlx" in tagset or lib == "mlx" or lib.startswith("mlx-") or lib.startswith("mlx_"):
        found.add("mlx")
    if (
        "safetensors" in tagset
        or ".safetensors" in suffixes
        or published_parameters(safetensors) is not None
    ):
        found.add("safetensors")
    return found


def primary_format(signals: set[str], *, prefer: str | None, library: str | None, safetensors) -> str:
    """One format for the row. ``prefer`` is the user's filter, when it matches."""
    if prefer and prefer not in {"", "any"} and prefer in signals:
        return prefer
    lib = (library or "").strip().lower()
    if "mlx" in signals and (lib == "mlx" or lib.startswith("mlx")):
        return "mlx"
    has_total = published_parameters(safetensors) is not None
    if "gguf" in signals and not has_total:
        return "gguf"
    if "safetensors" in signals:
        return "safetensors"
    if "onnx" in signals:
        return "onnx"
    if "gguf" in signals:
        return "gguf"
    if "mlx" in signals:
        return "mlx"
    return ""


def _storage_mb(size_bytes: int | None) -> float | None:
    if size_bytes is None:
        return None
    return size_bytes / (1024 * 1024)


def notebook_ok(parameters: int | None, storage_bytes: int | None) -> bool | None:
    """True/False when the Hub published a number. None when it did not."""
    if parameters is not None:
        return parameters <= NOTEBOOK_MAX_PARAMS
    mb = _storage_mb(storage_bytes)
    if mb is None:
        return None
    return mb <= NOTEBOOK_MAX_MB


def route_for_weights(
    *,
    signals: set[str],
    primary: str,
    parameters: int | None,
    storage_bytes: int | None,
    gguf_size_mb: float | None,
    gguf_fit: str | None,
    allow_local: bool,
) -> tuple[str, str]:
    """Return ``(route, reason)``. ``route`` is local, notebook, or hosted."""
    if (
        allow_local
        and gguf_size_mb is not None
        and gguf_size_mb <= LOCAL_GGUF_MAX_MB
        and gguf_fit in {"fits", "tight"}
    ):
        return (
            "local",
            f"GGUF file is {gguf_size_mb:.0f} MB, at or under the "
            f"{LOCAL_GGUF_MAX_MB} MB limit for a 4 GB laptop.",
        )

    if primary == "gguf" or ("gguf" in signals and primary == "" and gguf_size_mb is not None):
        if gguf_size_mb is not None and gguf_size_mb > LOCAL_GGUF_MAX_MB:
            return (
                "hosted",
                f"GGUF file is {gguf_size_mb:.0f} MB, over the "
                f"{LOCAL_GGUF_MAX_MB} MB limit for a 4 GB laptop. Hosted API.",
            )
        if gguf_fit == "won't fit":
            return (
                "hosted",
                "This GGUF does not fit on the laptop (memory or disk). Hosted API.",
            )
        extra = ""
        stored = storage_label(storage_bytes)
        if stored:
            extra = f" Published repo size: {stored}."
        return (
            "hosted",
            "No single GGUF file is small enough to run here. "
            "Projector files and split shards are not the local model."
            + extra
            + " Hosted API.",
        )

    if primary == "mlx":
        return (
            "hosted",
            "MLX weights are for Apple silicon, not this Windows laptop "
            "and not a free T4 notebook. Hosted API.",
        )

    if primary in {"safetensors", "onnx"}:
        decision = notebook_ok(parameters, storage_bytes)
        if decision is True:
            if parameters is not None:
                detail = f"{parameter_label(parameters)}, at or under {NOTEBOOK_MAX_PARAMS:,}"
            else:
                detail = f"repo size at or under {NOTEBOOK_MAX_MB} MB"
            return (
                "notebook",
                f"{primary} weights ({detail}) fit a free T4 (16 GB) in float16. "
                "Run the notebook on Kaggle or Colab.",
            )
        if decision is False:
            if parameters is not None and parameters > NOTEBOOK_MAX_PARAMS:
                because = (
                    f"{parameter_label(parameters)} is over the "
                    f"{NOTEBOOK_MAX_PARAMS:,} parameter limit for a free T4"
                )
            else:
                because = f"the published repo size is over {NOTEBOOK_MAX_MB} MB"
            return ("hosted", f"{because}. Hosted API, not a local download and not a T4 notebook.")
        return (
            "hosted",
            "The Hub did not publish a parameter count or a file size, "
            "so this is not offered as a notebook. Hosted API.",
        )

    if not signals:
        return (
            "hosted",
            "No GGUF, safetensors, or ONNX weights were published. Hosted API.",
        )
    return (
        "hosted",
        "These weights are not a small GGUF and not a safetensors or ONNX model "
        "that fits a free T4. Hosted API.",
    )


def annotate_gguf_row(row: dict) -> dict:
    """Fill format, kind, and route on a legacy GGUF search row. In place."""
    pipeline = row.get("pipeline_tag")
    row["format"] = "gguf"
    row["kind"] = kind_from_pipeline(str(pipeline) if pipeline else "")
    row.setdefault("parameters", None)
    row["parameter_label"] = parameter_label(row.get("parameters"))
    size = row.get("approx_size_mb")
    size_mb = float(size) if isinstance(size, (int, float)) and not isinstance(size, bool) else None
    fit = row.get("fit")
    if row.get("hosted_only") or size_mb is None:
        route = "hosted"
        reason = row.get("reason") or (
            "Too big to run on this laptop, or the file size was not published. Hosted API."
        )
    elif size_mb <= LOCAL_GGUF_MAX_MB and fit in {"fits", "tight"}:
        route = "local"
        reason = (
            f"GGUF file is {size_mb:.0f} MB, at or under the "
            f"{LOCAL_GGUF_MAX_MB} MB limit for a 4 GB laptop."
        )
    else:
        route = "hosted"
        reason = (
            f"GGUF file is {size_mb:.0f} MB, over the {LOCAL_GGUF_MAX_MB} MB limit "
            "for a 4 GB laptop. Hosted API."
        )
        if fit == "won't fit" and row.get("reason"):
            reason = str(row["reason"])
    row["route"] = route
    row["route_label"] = ROUTE_LABELS[route]
    row["route_reason"] = reason
    row["notebook"] = None
    row["free"] = False
    row.setdefault("price_label", "")
    row.setdefault("modality_label", "")
    return row


def choose_onnx_file(siblings) -> str | None:
    names = [name for name in sibling_names(siblings) if name.lower().endswith(".onnx")]
    if not names:
        return None
    for name in names:
        if name.lower().endswith("model.onnx"):
            return name
    return sorted(names)[0]


def notebook_snippet(hf_id: str, pipeline: str | None, fmt: str, onnx_file: str | None = None) -> str:
    """A cell with this model id already filled in. Nothing for the user to edit."""
    model_id = (hf_id or "").strip()
    tag = (pipeline or "").strip().lower()
    header = (
        "# Kaggle or Colab. Runtime -> GPU -> T4 (the free 16 GB GPU), then run this cell.\n"
        "# Public model. No API key. This does not run on the 4 GB laptop.\n"
        "# pip install -U transformers accelerate pillow\n"
    )
    if fmt == "onnx" and tag not in _VLM_PIPELINES and tag not in {"text-generation", "audio-text-to-text"}:
        filename = onnx_file or "model.onnx"
        return (
            header
            + "# pip install -U onnxruntime-gpu huggingface_hub\n"
            + "from huggingface_hub import hf_hub_download\n"
            + "import onnxruntime as ort\n\n"
            + f"model_id = {model_id!r}\n"
            + f"filename = {filename!r}\n"
            + "path = hf_hub_download(model_id, filename=filename)\n"
            + "session = ort.InferenceSession(path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])\n"
            + "print([(item.name, item.shape, item.type) for item in session.get_inputs()])\n"
        )
    if tag in _VLM_PIPELINES:
        return (
            header
            + "import torch\n"
            + "from PIL import Image\n"
            + "from transformers import AutoProcessor, AutoModelForImageTextToText\n\n"
            + f"model_id = {model_id!r}\n"
            + "processor = AutoProcessor.from_pretrained(model_id)\n"
            + "model = AutoModelForImageTextToText.from_pretrained(\n"
            + "    model_id, torch_dtype=torch.float16, device_map='auto',\n"
            + ")\n"
            + "image = Image.new('RGB', (64, 64), (180, 140, 60))\n"
            + "messages = [{\n"
            + "    'role': 'user',\n"
            + "    'content': [\n"
            + "        {'type': 'image', 'image': image},\n"
            + "        {'type': 'text', 'text': 'Describe this image in one sentence.'},\n"
            + "    ],\n"
            + "}]\n"
            + "inputs = processor.apply_chat_template(\n"
            + "    messages, add_generation_prompt=True, tokenize=True,\n"
            + "    return_dict=True, return_tensors='pt',\n"
            + ").to(model.device)\n"
            + "outputs = model.generate(**inputs, max_new_tokens=80)\n"
            + "print(processor.decode(outputs[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True))\n"
        )
    task = tag or "text-generation"
    if task == "audio-text-to-text":
        return (
            header
            + "import wave\n"
            + "from transformers import pipeline\n\n"
            + f"model_id = {model_id!r}\n"
            + "pipe = pipeline('audio-text-to-text', model=model_id, torch_dtype='auto', device_map='auto')\n"
            + "clip = '/tmp/silence.wav'\n"
            + "with wave.open(clip, 'w') as handle:\n"
            + "    handle.setnchannels(1)\n"
            + "    handle.setsampwidth(2)\n"
            + "    handle.setframerate(16000)\n"
            + "    handle.writeframes(b'\\x00\\x00' * 16000)\n"
            + "print(pipe(clip))\n"
        )
    return (
        header
        + "from transformers import pipeline\n\n"
        + f"model_id = {model_id!r}\n"
        + f"pipe = pipeline({task!r}, model=model_id, torch_dtype='auto', device_map='auto')\n"
        + "print(pipe('The first thing to check on a small battery is', max_new_tokens=80)[0]['generated_text'])\n"
    )


def listed_price(pricing) -> dict:
    """Per-token strings as the provider listed them. Missing keys stay missing."""
    if not isinstance(pricing, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("prompt", "completion", "input_cache_read", "web_search"):
        raw = pricing.get(key)
        if raw is None or raw == "":
            continue
        out[key] = str(raw)
    return out


def _per_million(raw: str) -> str | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    amount = value * 1_000_000
    if amount == 0:
        return "$0"
    text = f"{amount:.6f}".rstrip("0").rstrip(".")
    return f"${text}"


def price_label(pricing) -> str:
    """A short price line. Empty when the listing had no pricing object."""
    listed = listed_price(pricing)
    if not listed:
        return ""
    prompt = listed.get("prompt")
    completion = listed.get("completion")
    if prompt == "0" and completion == "0":
        return "listed price: 0"
    parts: list[str] = []
    if prompt is not None:
        shown = _per_million(prompt)
        parts.append(f"prompt {shown} per million tokens" if shown else f"prompt {prompt} per token")
    if completion is not None:
        shown = _per_million(completion)
        parts.append(
            f"completion {shown} per million tokens" if shown else f"completion {completion} per token"
        )
    if not parts:
        return ""
    return "listed price: " + ", ".join(parts)


def openrouter_row(item: dict) -> dict:
    """One OpenRouter catalog row. Always the hosted API route. No network."""
    model_id = str(item.get("id") or "").strip()
    arch = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
    inputs = list(arch.get("input_modalities") or [])
    outputs = list(arch.get("output_modalities") or [])
    open_weights = item.get("is_open_weight") is True
    hf_id = str(item.get("hugging_face_id") or "").strip()
    price = listed_price(item.get("pricing"))
    label = price_label(item.get("pricing"))
    free = model_id.endswith(":free")
    kind = kind_from_modalities(inputs)
    if open_weights:
        reason = "Hosted API on OpenRouter."
        if hf_id:
            reason += f" Open weights are published as {hf_id}; this row calls the API instead of downloading them."
        if label and "listed price: 0" not in label:
            reason += " The listed price is not free."
    else:
        reason = (
            "No open weights. Format is API-only, so this does not appear in a "
            "Hugging Face weight search. Hosted API on OpenRouter."
        )
    if free:
        reason += " The id ends with :free (about 20 requests a minute and 50 a day without credits)."
    context = item.get("context_length")
    context_n = int(context) if isinstance(context, int) and not isinstance(context, bool) else None
    return {
        "hf_id": hf_id,
        "openrouter_id": model_id,
        "name": str(item.get("name") or model_id),
        "format": "" if open_weights else "API-only",
        "kind": kind,
        "pipeline_tag": None,
        "input_modalities": inputs,
        "output_modalities": outputs,
        "modality_label": modality_label(inputs, outputs),
        "parameters": None,
        "parameter_label": "",
        "approx_size_mb": None,
        "size_label": "",
        "route": "hosted",
        "route_label": ROUTE_LABELS["hosted"],
        "route_reason": reason,
        "price": price,
        "price_label": label,
        "free": free,
        "open_weights": open_weights,
        "context_length": context_n,
        "downloads": 0,
        "likes": 0,
        "license": None,
        "gated": False,
        "fit": "",
        "reason": reason,
        "warning": "",
        "quant": "",
        "gguf_file": "",
        "gguf_path": "",
        "revision": "",
        "suggested_id": "",
        "in_catalog": None,
        "hosted_only": True,
        "notebook": None,
        "source": "openrouter",
    }
