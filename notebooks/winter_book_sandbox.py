"""Helpers for notebooks/winter_book_sandbox.ipynb.

The notebook is the thing the owner runs. This module holds the steps that
are awkward to read as one long cell: picking a GGUF file, installing
llama-cpp-python, registering the model, starting the app, and stopping it.

Nothing here changes the Flask app. The process is started through
``launch_winter_book.py``, which is what sets llama.cpp's GPU layers.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/galasfoundry/ModelWidgetTemplate.git"
BRANCH = "main"

# Same quant token the app's discovery uses, so Q4_K_M does not match Q4_K_S
# or Q4_0_4_4, and Unsloth's UD-Q4_K_M still counts as Q4_K_M.
_QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?"
    r"(?:Q[2-8](?:_[K01])?(?:_[SMLX]{1,2})?"
    r"|IQ[1-4](?:_[MNSXL]{1,3})?"
    r"|F16|BF16|FP16|F32))(?:[-_.]|$)",
    re.I,
)
# Projectors and drafters are not the chat model. Split pieces
# (00001-of-00002) are kept: they are parts of the model, and all of them
# are downloaded together.
_SIDECAR_RE = re.compile(
    r"(mmproj|mm-proj|projector|embed(?:ding)?|clip|eva-?clip|"
    r"encoder|lora|imatrix|dspark|drafter)",
    re.I,
)
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.I)

KIND_GGUF = "GGUF chat (the chat page)"
KIND_TEXT = "Text model (transformers)"
KIND_IMAGE = "Image model (transformers)"
KIND_CLASSIFIER = "Text classifier (transformers)"
KINDS = {
    KIND_GGUF: ("text-generation", "llama_cpp"),
    KIND_TEXT: ("text-generation", "transformers"),
    KIND_IMAGE: ("image-classification", "transformers"),
    KIND_CLASSIFIER: ("text-classification", "transformers"),
}

LLAMA_MODES = ("auto", "build-latest", "cpu-only", "skip")
CUDA_WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cu124"
CPU_WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"

STARTER_QUESTIONS = (
    "What should a household keep ready at home before a cold week in the UK, besides food?",
    "How can you tell a small off-grid battery is unhappy in freezing weather, without opening it up?",
    "What is a safe way to dry wet clothes indoors in winter when you cannot use a tumble dryer?",
)

SKIP_WHEN_TORCH_PRESENT = {"torch", "torchvision", "pytest"}


class SandboxError(Exception):
    """A problem written in plain English. The message is the whole explanation."""


def override(name: str, current):
    """Form value, unless a WINTER_BOOK_* variable is set (used by the CPU test)."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return current
    return raw.strip()


def override_int(name: str, current) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(current)
    try:
        return int(raw)
    except ValueError as exc:
        raise SandboxError(f"{name} must be a whole number, and {raw!r} is not.") from exc


def override_bool(name: str, current) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return bool(current)
    return raw in {"1", "true", "yes", "on"}


def redact(text: str, token: str) -> str:
    if token and len(token) > 6 and token in text:
        return text.replace(token, "[token]")
    return text


def requirement_name(line: str) -> str | None:
    body = line.split("#", 1)[0].strip()
    if not body or body.startswith("-"):
        return None
    name = re.split(r"[<>=!\[]", body, maxsplit=1)[0].strip()
    return name.lower() or None


def filtered_requirement_lines(text: str, skip_heavy: bool) -> list[str]:
    """Drop torch, torchvision, and pytest when torch is already installed."""
    skip = SKIP_WHEN_TORCH_PRESENT if skip_heavy else set()
    kept = []
    for line in text.splitlines():
        name = requirement_name(line)
        if name and name in skip:
            continue
        kept.append(line)
    return kept


def torch_imports() -> bool:
    try:
        import torch
    except Exception:
        return False
    return bool(getattr(torch, "__version__", ""))


def quant_of(filename: str) -> str | None:
    match = _QUANT_RE.search(Path(filename).name.replace(" ", "_"))
    if match is None:
        return None
    return match.group(1).upper().replace("FP16", "F16")


def canonical_quant(quant: str) -> str:
    name = (quant or "").upper()
    if name.startswith("UD-"):
        name = name[3:]
    return name


def is_sidecar(filename: str) -> bool:
    return bool(_SIDECAR_RE.search(Path(filename).name))


def shard_info(path: str) -> tuple[str, int, int] | None:
    """Return (group name, index, count) for a split GGUF, or None."""
    name = Path(path).name
    match = _SHARD_RE.search(name)
    if match is None:
        return None
    group = _SHARD_RE.sub("", name)
    return group, int(match.group(1)), int(match.group(2))


def _match_exact(ggufs: list[str], usable: list[str], exact: str, listed: str) -> str:
    matches = [
        path
        for path in ggufs
        if path == exact or Path(path).name == exact or path.endswith("/" + exact)
    ]
    if not matches:
        raise SandboxError(
            f"There is no file named {exact!r} in this repo. GGUF files here:\n{listed}\n"
            "Paste one of those names into the GGUF file box, or clear the box and set the quant."
        )
    full = [path for path in matches if path == exact]
    if full:
        chosen = full[0]
    elif len(matches) > 1:
        choices = "\n".join(f"  - {path}" for path in matches)
        raise SandboxError(
            f"More than one file matches {exact!r}. Paste the full path:\n{choices}"
        )
    else:
        chosen = matches[0]
    if is_sidecar(chosen):
        mains = "\n".join(f"  - {Path(path).name}" for path in usable) or "  (none)"
        raise SandboxError(
            f"{Path(chosen).name} is a helper that sits beside the model "
            "(a projector or a drafter). The app cannot chat with it. "
            f"Main model files here:\n{mains}"
        )
    return chosen


def _usable(paths: list[str]) -> list[str]:
    usable = []
    for path in paths:
        if not path.lower().endswith(".gguf"):
            continue
        if is_sidecar(path):
            continue
        usable.append(path)
    return usable


def choose_gguf(paths: list[str], quant: str, exact: str) -> list[str]:
    """Pick the GGUF file (or every piece of a split file) to download.

    Returns repo-relative paths. The first path is the one the app loads.
    """
    ggufs = [path for path in paths if path.lower().endswith(".gguf")]
    if not ggufs:
        raise SandboxError(
            "This repo has no .gguf files, so it is not a GGUF chat model. "
            "Change kind to Text model, Image model, or Text classifier, then run again. "
            "Those kinds answer on the model page. The chat page only runs GGUF models."
        )
    usable = _usable(ggufs)
    listed = "\n".join(f"  - {Path(path).name}" for path in ggufs)

    exact = (exact or "").strip()
    if exact:
        chosen = _match_exact(ggufs, usable, exact, listed)
        return _with_shards(chosen, usable)

    quant = (quant or "").strip()
    if not quant:
        raise SandboxError(
            "The quant box is empty. Type a quant such as Q4_K_M, or paste an exact "
            f"GGUF file name. Files here:\n{listed}"
        )
    want = canonical_quant(quant)
    groups: dict[str, dict] = {}
    for path in usable:
        found = quant_of(path)
        if found is None or canonical_quant(found) != want:
            continue
        info = shard_info(path)
        if info is None:
            key = "file:" + path
            groups[key] = {
                "paths": [path],
                "quant": found,
                "size_hint": 0,
                "exact": found.upper() == quant.upper(),
            }
        else:
            group_name, index, count = info
            key = "shard:" + str(Path(path).parent) + "/" + group_name
            slot = groups.setdefault(
                key,
                {"paths": [], "quant": found, "count": count, "exact": found.upper() == quant.upper()},
            )
            slot["paths"].append(path)
            slot["count"] = count
    if not groups:
        raise SandboxError(
            f"No GGUF file in this repo uses the quant {quant}. Files here:\n{listed}\n"
            "Change the quant box to a name you see in those files "
            "(Q4_K_M is the usual one), or paste an exact file name into the GGUF file box."
        )

    def sort_key(item: dict) -> tuple:
        # Prefer the quant name the owner typed, then a single file over a split,
        # then fewer path segments.
        return (0 if item["exact"] else 1, 0 if len(item["paths"]) == 1 else 1, item["paths"][0].count("/"))

    best = sorted(groups.values(), key=sort_key)[0]
    paths_out = _order_shards(best["paths"])
    if len(groups) > 1:
        names = ", ".join(Path(item["paths"][0]).name for item in sorted(groups.values(), key=sort_key))
        print(
            f"Several files match {quant}. Using {Path(paths_out[0]).name}. "
            f"The others were: {names}. "
            "Put a different name in the GGUF file box to override."
        )
    return paths_out


def _order_shards(paths: list[str]) -> list[str]:
    def key(path: str) -> tuple:
        info = shard_info(path)
        if info is None:
            return (0, path)
        return (info[1], path)

    ordered = sorted(paths, key=key)
    info = shard_info(ordered[0]) if ordered else None
    if info is not None:
        count = info[2]
        indexes = []
        for path in ordered:
            part = shard_info(path)
            if part is None or part[2] != count:
                raise SandboxError(
                    f"{Path(ordered[0]).name} is one piece of a split model, and the pieces do not agree. "
                    "Paste a single-file quant into the GGUF file box instead."
                )
            indexes.append(part[1])
        missing = [n for n in range(1, count + 1) if n not in indexes]
        if missing or len(indexes) != count:
            raise SandboxError(
                f"This quant is split into {count} pieces and "
                f"{'piece ' + ', '.join(str(n) for n in missing) + ' is' if missing else 'a piece is'} "
                "missing from the repo. Pick a quant that is one file "
                "(the table at the top is all single files)."
            )
        print(
            f"This quant is stored as {count} pieces. All of them will be downloaded. "
            "The app loads the first piece and finds the rest beside it."
        )
    return ordered


def _with_shards(chosen: str, usable: list[str]) -> list[str]:
    info = shard_info(chosen)
    if info is None:
        return [chosen]
    group_name, _index, count = info
    siblings = []
    for path in usable:
        part = shard_info(path)
        if part is None:
            continue
        if part[0] == group_name and Path(path).parent == Path(chosen).parent and part[2] == count:
            siblings.append(path)
    return _order_shards(siblings or [chosen])


def _hub():
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SandboxError(
            "huggingface_hub is not installed. Run the install cell first "
            "(it installs requirements.txt)."
        ) from exc
    return HfApi


def explain_hub_failure(exc: Exception, model_id: str, token: str) -> str:
    """Plain-English text for a Hugging Face failure.

    A missing repo's error text mentions gated repos as a hint. The exception
    type decides which sentence we show, so a typo is not described as gated.
    """
    name = type(exc).__name__
    text = redact(str(exc), token)
    lowered = text.lower()
    not_found = (
        f"No Hugging Face model is named {model_id!r}. "
        "The box should look like unsloth/gemma-3-270m-it-GGUF "
        "(the name on the model page, with a slash). "
        "Check the spelling, or pick a name from the table at the top. "
        "If the model is private or gated, add a token. Public models do not need one."
    )
    gated = (
        f"{model_id} is gated. Open its page on Hugging Face, accept the terms, "
        "then create a token at https://huggingface.co/settings/tokens . "
        "Paste it into the token box, or in Colab open the key icon and save it "
        "as a secret named HF_TOKEN. Then run again."
    )
    if name == "GatedRepoError":
        return gated
    if name in {"RepositoryNotFoundError", "RevisionNotFoundError"} or "repository not found" in lowered:
        if token:
            return not_found + " The token was sent and Hugging Face still did not find that name."
        return not_found
    if "401" in text or "403" in text or "restricted" in lowered:
        if token:
            return (
                f"Hugging Face refused {model_id} with the token that was sent. "
                "Check the token, and accept the model's terms on its page if it is gated."
            )
        if "403" in text:
            return gated
        return not_found
    return f"Hugging Face could not be reached for {model_id}: {text}"


def describe_repo(model_id: str, token: str) -> dict:
    """Return sha, file paths, and whether the repo is gated. Raises SandboxError."""
    HfApi = _hub()
    api = HfApi(token=token or None)
    try:
        info = api.model_info(model_id)
    except Exception as exc:
        raise SandboxError(explain_hub_failure(exc, model_id, token)) from exc
    canonical = getattr(info, "id", None) or model_id
    sha = getattr(info, "sha", None) or ""
    if not sha:
        raise SandboxError(f"Hugging Face did not return a commit for {canonical}. Try the name again.")
    gated = getattr(info, "gated", False)
    if gated and not token:
        raise SandboxError(explain_hub_failure(RuntimeError("gated"), canonical, token))
    try:
        files = list(api.list_repo_files(canonical, revision=sha))
    except Exception as exc:
        raise SandboxError(explain_hub_failure(exc, canonical, token)) from exc
    return {"model_id": canonical, "sha": sha, "files": files, "gated": bool(gated)}


def _weights_dir(repo: Path) -> Path:
    path = repo / "weights"
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_files(model_id: str, sha: str, files: list[str], weights: Path, token: str) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SandboxError(
            "huggingface_hub is not installed. Run the install cell first."
        ) from exc
    last = None
    last_name = ""
    for name in files:
        print(f"Downloading {name} ...")
        try:
            last = hf_hub_download(
                repo_id=model_id,
                filename=name,
                revision=sha,
                cache_dir=str(weights),
                token=token or None,
            )
        except Exception as exc:
            raise SandboxError(
                f"Could not download {name} from {model_id}. "
                + explain_hub_failure(exc, model_id, token)
            ) from exc
        last_name = name
    if last is None:
        raise SandboxError("Nothing was downloaded.")
    # The file is usually a symlink into blobs/. Walk up past the relative path
    # so a file in a subfolder still lands on snapshots/<commit>/.
    snapshot = Path(last).parents[len(Path(last_name).parts) - 1].resolve()
    for name in files:
        if not (snapshot / name).is_file():
            raise SandboxError(
                f"Download finished but {name} is not in {snapshot}. "
                "Run this cell again. If it still fails, the quant may be stored in a way this app cannot load."
            )
    return snapshot


def download_transformers_snapshot(model_id: str, sha: str, weights: Path, token: str) -> Path:
    """Download a normal Hugging Face snapshot the same way the app does."""
    if token:
        os.environ["HF_TOKEN"] = token
    # The app resolves imports from the repo root.
    repo = weights.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from paths import download_weights
    except ImportError as exc:
        raise SandboxError(
            "The app code is not on the path yet. Run the cell that downloads the app first."
        ) from exc
    try:
        return Path(download_weights(model_id, sha, weights))
    except Exception as exc:
        raise SandboxError(
            f"Could not download {model_id}. " + explain_hub_failure(exc, model_id, token)
        ) from exc


def _slug(model_id: str, quant: str, filename: str) -> str:
    raw = f"{model_id}-{quant or Path(filename).stem}"
    slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    return ("sandbox-" + slug)[:80]


def _read_user_models(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SandboxError(
            f"{path} is not valid JSON ({exc}). Delete that file and run this cell again."
        ) from exc
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return []
    return [item for item in models if isinstance(item, dict)]


def _write_user_models(path: Path, models: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "description": "Models added through Discover. Not committed to git.",
        "models": models,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def register_gguf(repo: Path, model_id: str, sha: str, filename: str, quant: str, size_bytes: int) -> str:
    """Write a catalog row so /api/chat will accept this model. Returns the catalog id."""
    entry_id = _slug(model_id, quant, filename)
    size_mb = round(size_bytes / (1024 * 1024)) if size_bytes else None
    entry = {
        "id": entry_id,
        "name": f"{model_id.split('/')[-1]} ({quant or 'GGUF'})",
        "hf_id": model_id,
        "revision": sha,
        "gguf_file": filename,
        "task": "text-generation",
        "backend": "llama_cpp",
        "category": "llm",
        "status": "downloadable",
        "approx_size_mb": size_mb,
        "min_ram_gb": 1,
        "description": f"Added by the sandbox notebook. {model_id} / {filename}.",
        "theme_tags": ["llm", "chat", "gguf", "sandbox"],
        "source": "user",
    }
    path = repo / "config" / "models_user.json"
    models = [item for item in _read_user_models(path) if item.get("id") != entry_id]
    models.append(entry)
    _write_user_models(path, models)
    print(f"Registered {entry_id} in config/models_user.json (this file is not committed).")
    return entry_id


def prepare_model(repo: Path, model_id: str, quant: str, exact: str, kind: str, token: str) -> dict:
    """Pin a commit, download the weights, and register a GGUF model for chat."""
    repo = Path(repo)
    model_id = (model_id or "").strip()
    if model_id.count("/") != 1 or any(ch.isspace() for ch in model_id):
        raise SandboxError(
            "The model box should be a Hugging Face name with one slash, "
            "such as unsloth/gemma-3-270m-it-GGUF."
        )
    if kind not in KINDS:
        raise SandboxError(
            "Kind must be one of: " + "; ".join(KINDS) + "."
        )
    task, backend = KINDS[kind]
    if kind == KIND_IMAGE and model_id.startswith("timm/"):
        backend = "timm"
        print("This repo is under timm/, so the app will use the timm image backend.")

    described = describe_repo(model_id, token)
    model_id = described["model_id"]
    sha = described["sha"]
    files = described["files"]
    print(f"Pinned commit: {sha}")
    ggufs = [name for name in files if name.lower().endswith(".gguf")]
    if ggufs:
        print("GGUF files in this repo:")
        for name in ggufs:
            print(f"  - {name}")
    else:
        print("This repo has no .gguf files.")

    weights = _weights_dir(repo)
    catalog_id = ""
    model_file = ""
    snapshot = None
    model_dir = ""

    if kind == KIND_GGUF:
        chosen = choose_gguf(files, quant, exact)
        model_file = chosen[0]
        snapshot = download_files(model_id, sha, chosen, weights, token)
        size = sum((snapshot / name).stat().st_size for name in chosen)
        catalog_id = register_gguf(repo, model_id, sha, model_file, quant_of(model_file) or quant, size)
        print(f"Weights: {snapshot / model_file} ({size / (1024 * 1024):.0f} MB)")
    else:
        if not ggufs and not any(
            name.endswith(suffix)
            for name in files
            for suffix in ("config.json", "model.safetensors", "pytorch_model.bin")
        ):
            raise SandboxError(
                "This repo has no config.json or model weights the transformers backend can load, "
                "and no .gguf files either. Check the model name."
            )
        if ggufs and not any(name.endswith("config.json") or name.endswith(".safetensors") for name in files):
            raise SandboxError(
                "This repo is GGUF weights, not a transformers model. "
                "Set kind to GGUF chat (the chat page). "
                "The chat page is the one that runs a GGUF file. "
                "Text, image, and classifier kinds use /api/predict on the model page."
            )
        print(f"Downloading the transformers snapshot for {model_id}. This can be large.")
        snapshot = download_transformers_snapshot(model_id, sha, weights, token)
        print(f"Weights: {snapshot}")
        print(
            "Transformers models are not added to the chat catalog. "
            "The model page and /api/predict will use this model. "
            "The chat page is only for GGUF."
        )

    if snapshot is not None:
        # weights/models--org--name/snapshots/<sha>/file
        for candidate in snapshot.parents:
            if candidate.name.startswith("models--"):
                model_dir = str(candidate)
                break

    return {
        "model_id": model_id,
        "sha": sha,
        "task": task,
        "backend": backend,
        "model_file": model_file,
        "kind": kind,
        "catalog_id": catalog_id,
        "snapshot": str(snapshot) if snapshot else "",
        "model_dir": model_dir,
        "quant": quant_of(model_file) or (quant or "").strip(),
    }


def prepare_repo() -> Path:
    override_root = os.environ.get("WINTER_BOOK_ROOT", "").strip()
    if override_root:
        root = Path(override_root).expanduser().resolve()
        if not (root / "app.py").is_file():
            raise SandboxError(f"{root} has no app.py. Set WINTER_BOOK_ROOT to the app folder.")
        print(f"Using the copy of the app at {root}.")
        return root

    parent = Path("/content") if Path("/content").is_dir() else Path.cwd()
    if Path("/kaggle/working").is_dir():
        parent = Path("/kaggle/working")
    dest = parent / "ModelWidgetTemplate"
    if (dest / "app.py").is_file() and (dest / ".git").is_dir():
        print(f"Updating {dest} to the latest {BRANCH}...")
        subprocess.check_call(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", BRANCH])
        subprocess.check_call(["git", "-C", str(dest), "checkout", BRANCH])
        subprocess.check_call(["git", "-C", str(dest), "reset", "--hard", f"origin/{BRANCH}"])
    elif dest.exists():
        raise SandboxError(
            f"{dest} already exists and is not a checkout of the app. Move that folder aside and run again."
        )
    else:
        print(f"Downloading the app from GitHub ({BRANCH})...")
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(dest)]
        )
    print(f"App folder: {dest}")
    return dest.resolve()


def install_requirements(repo: Path) -> None:
    req = repo / "requirements.txt"
    if not req.is_file():
        raise SandboxError(f"No requirements.txt in {repo}.")
    skip = torch_imports()
    lines = filtered_requirement_lines(req.read_text(encoding="utf-8"), skip)
    if skip:
        print("PyTorch already imports. Skipping torch, torchvision, and pytest.")
    else:
        print(
            "PyTorch is not installed yet, so it will be installed from requirements.txt. "
            "That download is large."
        )
    target = Path(os.environ.get("TMPDIR", "/tmp")) / "winter-book-requirements.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Installing {target} ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(target)])


def _llama_status() -> tuple[str, bool]:
    code = (
        "import llama_cpp\n"
        "print(getattr(llama_cpp, '__version__', 'unknown'))\n"
        "fn = getattr(llama_cpp, 'llama_supports_gpu_offload', None)\n"
        "print('GPU' if fn and fn() else 'CPU')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if len(lines) < 2:
        raise SandboxError("llama-cpp-python imported, but did not report a version.")
    return lines[0], lines[-1] == "GPU"


def _has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def _compile_llama(cuda: bool) -> None:
    env = os.environ.copy()
    if cuda:
        env["CMAKE_ARGS"] = "-DGGML_CUDA=on"
        env["FORCE_CMAKE"] = "1"
        nvcc = shutil.which("nvcc")
        if nvcc:
            env["CUDACXX"] = nvcc
        print("Compiling llama-cpp-python with -DGGML_CUDA=on. This often takes several minutes.")
    else:
        env["CMAKE_ARGS"] = "-DGGML_CUDA=off"
        env["FORCE_CMAKE"] = "1"
        print("Compiling llama-cpp-python for CPU.")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-U",
            "llama-cpp-python",
            "--no-binary=llama-cpp-python",
            "--no-cache-dir",
            "--force-reinstall",
        ],
        env=env,
    )


def install_llama(mode: str) -> None:
    mode = (mode or "auto").strip().lower()
    if mode not in LLAMA_MODES:
        raise SandboxError(
            "Llama install must be auto, build-latest, cpu-only, or skip. "
            f"{mode!r} is not one of those."
        )
    if mode == "skip":
        print(
            "Skipping llama-cpp-python. GGUF chat will not run. "
            "Text, image, and classifier models still work on the model page."
        )
        return
    if mode == "cpu-only":
        print("Installing the prebuilt CPU wheel of llama-cpp-python.")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-U",
                "llama-cpp-python",
                "--prefer-binary",
                "--extra-index-url",
                CPU_WHEEL_INDEX,
            ]
        )
    elif mode == "build-latest":
        _compile_llama(cuda=True)
    else:
        # auto
        if not _has_nvidia():
            print("No NVIDIA GPU detected. Installing the CPU build of llama-cpp-python.")
            subprocess.check_call(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-U",
                    "llama-cpp-python",
                    "--prefer-binary",
                    "--extra-index-url",
                    CPU_WHEEL_INDEX,
                ]
            )
        else:
            print("Trying the prebuilt CUDA wheel (cu124)...")
            try:
                subprocess.check_call(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-U",
                        "llama-cpp-python",
                        "--extra-index-url",
                        CUDA_WHEEL_INDEX,
                    ]
                )
            except subprocess.CalledProcessError as exc:
                print(f"The prebuilt CUDA wheel did not install ({exc.returncode}). Compiling instead.")
                _compile_llama(cuda=True)
            else:
                try:
                    version, gpu = _llama_status()
                except (subprocess.CalledProcessError, SandboxError):
                    version, gpu = "", False
                if gpu:
                    print(f"llama-cpp-python {version} can use the GPU.")
                    return
                print(
                    "That build cannot move layers onto the GPU. "
                    "Compiling llama-cpp-python with -DGGML_CUDA=on."
                )
                _compile_llama(cuda=True)
    version, gpu = _llama_status()
    where = "GPU offload is available" if gpu else "this build runs on CPU"
    print(f"llama-cpp-python {version}: {where}.")


def state_path(repo: Path) -> Path:
    parent = repo.parent
    if parent.is_dir() and os.access(parent, os.W_OK):
        return parent / "winter_book_run.json"
    return Path(os.environ.get("TMPDIR", "/tmp")) / "winter_book_run.json"


def session_path(repo: Path) -> Path:
    return state_path(repo).with_name("winter_book_answers.json")


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _port_open(port: int) -> bool:
    import socket

    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _delete_model_cache(model_dir: Path) -> None:
    """Remove a downloaded repo folder and the blob files it pointed at.

    Hugging Face stores the bytes in ``weights/blobs`` and puts a symlink in
    the snapshot. Deleting only the symlink leaves the file on disk.
    """
    blobs: list[Path] = []
    if model_dir.is_dir():
        for path in model_dir.rglob("*"):
            if not path.is_symlink():
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved.is_file() and "blobs" in resolved.parts:
                blobs.append(resolved)
    weights = model_dir.parent
    lock_dir = weights / ".locks" / model_dir.name
    if model_dir.is_dir():
        shutil.rmtree(model_dir)
    for blob in blobs:
        for extra in (blob, Path(str(blob) + ".lock"), Path(str(blob) + ".refs")):
            if extra.is_file() or extra.is_symlink():
                extra.unlink()
        parent = blob.parent
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    if lock_dir.is_dir():
        shutil.rmtree(lock_dir, ignore_errors=True)


def _stop_pid(pid: int) -> None:
    if not _alive(pid):
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    deadline = time.time() + 8
    while time.time() < deadline and _alive(pid):
        time.sleep(0.2)
    if _alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def stop_recorded(repo: Path, delete: bool = False, quiet: bool = False) -> None:
    path = state_path(repo)
    data = _read_json(path)
    if not data:
        if not quiet:
            print("No app from this notebook is recorded as running.")
        if not delete:
            return
    app_pid = int(data.get("app_pid") or 0)
    tunnel_pid = int(data.get("tunnel_pid") or 0)
    if app_pid:
        print(f"Stopping the app (pid {app_pid}).")
        _stop_pid(app_pid)
    if tunnel_pid:
        print(f"Stopping the public link (pid {tunnel_pid}).")
        _stop_pid(tunnel_pid)
    port = int(data.get("port") or 0)
    if port and _port_open(port):
        print(f"Port {port} is still open. If a window is still up, close it and run this cell again.")
    else:
        print("The app is stopped. A Colab or Kaggle link from this run will no longer open.")
    if delete:
        model_dir = data.get("model_dir") or ""
        catalog_id = data.get("catalog_id") or ""
        repo_path = Path(data.get("repo") or repo)
        if model_dir:
            target = Path(model_dir)
            if target.is_dir() and target.name.startswith("models--"):
                _delete_model_cache(target)
                print(f"Deleted {target}.")
            else:
                print(f"Did not delete {target}: it is not a downloaded model folder.")
        if catalog_id:
            user_file = repo_path / "config" / "models_user.json"
            models = [item for item in _read_user_models(user_file) if item.get("id") != catalog_id]
            if user_file.is_file():
                _write_user_models(user_file, models)
                print(f"Removed {catalog_id} from config/models_user.json.")
    if path.is_file() and not _port_open(int(data.get("port") or 0)):
        # Keep the file when delete is false so a later delete still knows the folder.
        if delete or not _alive(app_pid):
            remaining = dict(data)
            remaining["app_pid"] = 0
            remaining["tunnel_pid"] = 0
            if delete:
                remaining["model_dir"] = ""
            path.write_text(json.dumps(remaining, indent=2) + "\n", encoding="utf-8")


def _tail(path: Path, n: int = 40) -> str:
    if not path.is_file():
        return "(no server log)"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def start_app(repo: Path, model: dict, gpu_layers: int, n_ctx: int, max_tokens: int, token: str, port: int = 5000) -> dict:
    """Launch the app in the background through the GPU-layer launcher."""
    if _port_open(port):
        # A previous Run all may still be up. Stop that one first.
        print(f"Port {port} is in use. Stopping the previous notebook server first.")
        stop_recorded(repo, delete=False)
        if _port_open(port):
            raise SandboxError(
                f"Port {port} is already in use by something else. "
                "Stop that program, or set PORT, and run again."
            )

    launcher = repo / "notebooks" / "launch_winter_book.py"
    if not launcher.is_file():
        raise SandboxError(
            f"Missing {launcher}. The app folder does not have the sandbox launcher. "
            "Update the checkout to a version that includes notebooks/launch_winter_book.py."
        )
    log_path = Path(os.environ.get("TMPDIR", "/tmp")) / "winter_book_server.log"
    env = os.environ.copy()
    env.update(
        {
            "MODEL_ID": model["model_id"],
            "MODEL_REVISION": model["sha"],
            "MODEL_TASK": model["task"],
            "MODEL_BACKEND": model["backend"],
            "MODEL_FILE": model.get("model_file") or "",
            "LLAMA_N_CTX": str(n_ctx),
            "CHAT_MAX_TOKENS": str(max_tokens),
            "MAX_NEW_TOKENS": str(max_tokens),
            "WEIGHTS_DIR": "weights",
            "LAZY_LOAD": "1",
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "LLAMA_N_GPU_LAYERS": str(gpu_layers),
            "PYTHONUNBUFFERED": "1",
        }
    )
    if token:
        env["HF_TOKEN"] = token
    else:
        env.pop("HF_TOKEN", None)
    # A shell MODEL_WEIGHTS would pin a different checkpoint and ignore the download.
    env.pop("MODEL_WEIGHTS", None)

    log_handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(launcher)],
        cwd=str(repo),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_handle.close()
    record = {
        "app_pid": proc.pid,
        "tunnel_pid": 0,
        "port": port,
        "repo": str(repo),
        "model_dir": model.get("model_dir") or "",
        "catalog_id": model.get("catalog_id") or "",
        "log": str(log_path),
        "model_id": model["model_id"],
        "kind": model["kind"],
    }
    state_path(repo).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"App process {proc.pid}. Log: {log_path}")
    return record


def wait_until_healthy(record: dict, timeout: float = 120) -> dict:
    port = int(record["port"])
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + timeout
    last_error = ""
    while time.time() < deadline:
        if not _alive(int(record["app_pid"])):
            raise SandboxError(
                "The app stopped while it was starting.\n" + _tail(Path(record["log"]))
            )
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=3) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if body.get("status") == "ok":
                print("The app is answering.")
                return body
        except Exception as exc:
            last_error = str(exc)
        time.sleep(1)
    raise SandboxError(
        f"The app did not become ready ({last_error}).\n" + _tail(Path(record["log"]))
    )


def fetch_json(port: int, path: str) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise SandboxError(f"Could not read {path}: {exc}") from exc


def print_gpu_memory() -> None:
    if shutil.which("nvidia-smi") is None:
        print("No GPU, so there is no GPU memory to show.")
        return
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        print(f"nvidia-smi failed ({exc.returncode}).")
        return
    for line in out.strip().splitlines():
        print(f"GPU memory: {line}")


def in_kaggle() -> bool:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return True
    return Path("/kaggle/working").is_dir()


def open_in_colab(port: int) -> str | None:
    try:
        from google.colab import output
    except Exception:
        return None
    try:
        output.serve_kernel_port_as_window(port, path="/home")
    except TypeError:
        output.serve_kernel_port_as_window(port)
    url = output.eval_js(f"google.colab.kernel.proxyPort({int(port)})")
    if not isinstance(url, str) or not url.strip():
        raise SandboxError("Colab did not return a proxy link. Use Runtime > Run all again.")
    return url.strip()


def _ensure_cloudflared() -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    dest = Path(os.environ.get("TMPDIR", "/tmp")) / "cloudflared"
    if not dest.is_file():
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        print("Downloading cloudflared for a public link...")
        urllib.request.urlretrieve(url, dest)
        dest.chmod(0o755)
    return str(dest)


def open_kaggle_tunnel(repo: Path, port: int) -> str:
    binary = _ensure_cloudflared()
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    path = state_path(repo)
    data = _read_json(path)
    data["tunnel_pid"] = proc.pid
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    url = ""
    deadline = time.time() + 40
    assert proc.stdout is not None
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            continue
        match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if match:
            url = match.group(0)
            break
    if not url:
        _stop_pid(proc.pid)
        raise SandboxError(
            "cloudflared did not print a public link. The app is still running on this machine "
            f"at http://127.0.0.1:{port}/home ."
        )
    print("This link is public. Anyone who has it can open the app until you run the stop cell.")
    return url


def print_links(base: str) -> None:
    root = base.rstrip("/")
    print(f"Home (start here): {root}/home")
    print(f"Chat:              {root}/chat")
    print(f"Model page:        {root}/")
    print(f"Videos:            {root}/videos")


def open_app(repo: Path, port: int) -> str:
    colab = open_in_colab(port)
    if colab:
        print("A Colab window should have opened. If it did not, use these links:")
        print_links(colab)
        return colab
    if in_kaggle():
        url = open_kaggle_tunnel(repo, port)
        print_links(url)
        return url
    local = f"http://127.0.0.1:{port}"
    print("This session is not Colab or Kaggle. The app is on this machine:")
    print_links(local)
    return local


def _ask_chat(port: int, prompt: str, timeout: float = 600) -> dict:
    url = f"http://127.0.0.1:{port}/api/chat"
    payload = json.dumps({"messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    started = time.perf_counter()
    first = None
    parts: list[str] = []
    count = 0
    error = ""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[len("data:") :].strip())
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    error = str(event["error"])
                    break
                token = event.get("token")
                if token:
                    if first is None:
                        first = time.perf_counter() - started
                    parts.append(token)
                    count += 1
                if event.get("done"):
                    break
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SandboxError(f"Chat refused the prompt ({exc.code}): {detail}") from exc
    elapsed = time.perf_counter() - started
    if error:
        raise SandboxError(f"Chat failed: {error}")
    rate = (count / elapsed) if elapsed and count else 0.0
    return {
        "prompt": prompt,
        "reply": "".join(parts),
        "first_token_s": first,
        "tokens": count,
        "tokens_per_s": rate,
        "elapsed_s": elapsed,
        "streamed": True,
    }


def _ask_predict(port: int, prompt: str, timeout: float = 600) -> dict:
    url = f"http://127.0.0.1:{port}/api/predict"
    payload = json.dumps({"text": prompt}).encode("utf-8")
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SandboxError(f"Predict refused the prompt ({exc.code}): {detail}") from exc
    elapsed = time.perf_counter() - started
    text = body.get("text") if isinstance(body.get("text"), str) else ""
    if not text:
        rows = body.get("results") or []
        bits = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            label = row.get("label") or row.get("text") or ""
            score = row.get("score")
            if score is None:
                bits.append(str(label))
            else:
                bits.append(f"{label} ({score})")
        text = "; ".join(bits)
    words = len(text.split()) if text else 0
    rate = (words / elapsed) if elapsed and words else 0.0
    return {
        "prompt": prompt,
        "reply": text,
        "first_token_s": elapsed,
        "tokens": words,
        "tokens_per_s": rate,
        "elapsed_s": elapsed,
        "streamed": False,
    }


def run_questions(record: dict, kind: str, one_prompt: str) -> list[dict]:
    port = int(record["port"])
    prompts = []
    if (one_prompt or "").strip():
        prompts.append(one_prompt.strip())
    prompts.extend(STARTER_QUESTIONS)
    if kind == KIND_IMAGE:
        print(
            "This is an image model. There is no text prompt to send. "
            "Open the app link and upload a picture on the model page."
        )
        return [
            {
                "prompt": "(image upload)",
                "reply": "Image model: open the model page and upload a picture.",
                "first_token_s": None,
                "tokens": 0,
                "tokens_per_s": None,
                "elapsed_s": None,
                "streamed": False,
            }
        ]
    if kind == KIND_GGUF:
        status = fetch_json(port, "/api/chat/status")
        print("Chat status:", json.dumps({k: status.get(k) for k in ("ready", "reason", "message", "active_chat_model", "n_ctx", "chat_max_tokens")}, indent=2))
        if not status.get("ready"):
            raise SandboxError(
                "The chat page is not ready: "
                + str(status.get("message") or status.get("reason"))
                + "\n"
                + _tail(Path(record["log"]))
            )
        print("The first reply includes the time to load the model.")
        ask = _ask_chat
    else:
        print(
            "This kind of model does not use the chat page. "
            "The questions go to /api/predict, which returns the whole answer at once, "
            "so the first-token time is the full reply and the rate is words per second."
        )
        ask = _ask_predict
    answers = []
    for index, prompt in enumerate(prompts):
        print("\n" + "=" * 72)
        print("Question:", prompt)
        answer = ask(port, prompt)
        answers.append(answer)
        print(answer["reply"] or "(empty reply)")
        if answer["first_token_s"] is None:
            continue
        if answer["streamed"]:
            first = answer["first_token_s"]
            print(
                f"First token {first:.2f}s. {answer['tokens']} tokens in {answer['elapsed_s']:.1f}s "
                f"({answer['tokens_per_s']:.2f} tokens/s)."
            )
            if index == 0:
                print("That first-token time includes loading the model. Later questions do not.")
        else:
            print(
                f"Whole reply in {answer['elapsed_s']:.1f}s "
                f"(about {answer['tokens_per_s']:.2f} words/s; this model does not stream tokens)."
            )
    return answers


def record_run(repo: Path, model: dict, answers: list[dict]) -> dict:
    path = session_path(repo)
    data = _read_json(path)
    runs = data.get("runs") if isinstance(data.get("runs"), list) else []
    label = model["model_id"]
    if model.get("model_file"):
        label += " · " + Path(model["model_file"]).name
    else:
        label += " · " + model["kind"]
    run = {
        "label": label,
        "model_id": model["model_id"],
        "revision": model["sha"],
        "kind": model["kind"],
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "answers": answers,
    }
    runs.append(run)
    path.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved this run for the comparison ({path}).")
    return run


def render_comparison(runs: list[dict]) -> str:
    prompts: list[str] = []
    for run in runs:
        for answer in run.get("answers") or []:
            prompt = answer.get("prompt") or ""
            if prompt not in prompts:
                prompts.append(prompt)
    lines = []
    if len(runs) < 2:
        lines.append(
            "Only one model has been tried in this session. "
            "Run the notebook again with another model id and the answers will sit next to these."
        )
        lines.append("")
    for prompt in prompts:
        lines.append("=" * 72)
        lines.append("Question: " + prompt)
        lines.append("-" * 72)
        for run in runs:
            match = next(
                (item for item in run.get("answers") or [] if item.get("prompt") == prompt),
                None,
            )
            lines.append(f"[{run.get('label') or run.get('model_id')}]")
            if match is None:
                lines.append("  (no answer)")
                lines.append("")
                continue
            lines.append(match.get("reply") or "(empty reply)")
            if match.get("first_token_s") is not None and match.get("tokens_per_s") is not None:
                unit = "tokens/s" if match.get("streamed") else "words/s"
                lines.append(
                    f"  first token {match['first_token_s']:.2f}s, {match['tokens_per_s']:.2f} {unit}"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def load_runs(repo: Path) -> list[dict]:
    data = _read_json(session_path(repo))
    runs = data.get("runs")
    return runs if isinstance(runs, list) else []
