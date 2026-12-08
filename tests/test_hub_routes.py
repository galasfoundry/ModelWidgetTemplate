"""Format, kind, and route from recorded Hub and OpenRouter JSON. No live network."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlparse

from app import create_app
from modelwidget import classify, discover, hosted
from modelwidget.discover import DiscoveryError
from modelwidget.settings import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, Settings

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf_discover"
SAMPLES = json.loads((FIXTURES / "hub_samples.json").read_text(encoding="utf-8"))
OPENROUTER = json.loads((FIXTURES / "openrouter_models.json").read_text(encoding="utf-8"))

CAPS_4G = {
    "ram_total_gb": 4.0,
    "ram_available_gb": 2.5,
    "disk_free_mb": 20_000.0,
    "cuda_available": False,
    "backends": {"timm": True, "transformers": True, "llama_cpp": True},
}


def _fetch(url: str, token: str | None = None, timeout: int = 20):
    parsed = urlparse(url)
    if "openrouter.ai" in (parsed.netloc or ""):
        assert token in (None, "")
        return OPENROUTER
    path = unquote(parsed.path)
    if path == "/api/models":
        return SAMPLES["search"]
    if path.endswith("/tree") or "/tree/" in path:
        rest = path[len("/api/models/") :]
        repo, _, _rev = rest.partition("/tree/")
        trees = SAMPLES["trees"]
        if repo not in trees:
            raise DiscoveryError(f"no fixture tree for {repo}")
        return trees[repo]
    if path.startswith("/api/models/"):
        repo = path[len("/api/models/") :]
        models = SAMPLES["models"]
        if repo not in models:
            raise DiscoveryError(f"no fixture detail for {repo}")
        return models[repo]
    raise DiscoveryError(f"unexpected url {url}")


def _search(query: str, **kwargs):
    return discover.search_models(
        query,
        CAPS_4G,
        fetch=_fetch,
        catalog_file=None,
        weight_format=kwargs.get("weight_format", "any"),
        pipeline=kwargs.get("pipeline", "any"),
        token=kwargs.get("token"),
    )


def _by_hf(payload, hf_id):
    rows = [
        row
        for row in payload["results"]
        if row.get("hf_id") == hf_id and not row.get("openrouter_id")
    ]
    assert rows, hf_id
    return rows[0]


def _by_or(payload, model_id):
    rows = [row for row in payload["results"] if row.get("openrouter_id") == model_id]
    assert rows, model_id
    return rows[0]


def test_recorded_parameter_count_is_not_invented_from_the_name():
    kimi = SAMPLES["models"]["moonshotai/Kimi-K3.1-Pro"]
    assert classify.published_parameters(kimi["safetensors"]) == kimi["safetensors"]["total"]
    assert classify.published_parameters(kimi["safetensors"]) == 2_780_110_363_392
    assert classify.published_storage_bytes(kimi) == 1_561_355_732_732
    assert classify.published_parameters({}) is None
    assert classify.published_parameters(None) is None
    named = {"id": "someone/Absolutely-7B", "safetensors": None, "usedStorage": None}
    assert classify.published_parameters(named.get("safetensors")) is None
    route, _reason = classify.route_for_weights(
        signals=set(),
        primary="",
        parameters=None,
        storage_bytes=None,
        gguf_size_mb=None,
        gguf_fit=None,
        allow_local=True,
    )
    assert route == "hosted"


def test_kind_follows_pipeline_tag():
    assert classify.kind_from_pipeline("text-generation") == "text"
    assert classify.kind_from_pipeline("image-text-to-text") == "vision-language"
    assert classify.kind_from_pipeline("video-text-to-text") == "vision-language"
    assert classify.kind_from_pipeline("audio-text-to-text") == "audio"
    assert classify.kind_from_pipeline("audio-classification") == "audio"
    assert classify.kind_from_pipeline("any-to-any") == "omni"
    assert classify.kind_from_pipeline("not-a-real-pipeline") == ""


def test_muse_ember_is_api_only_hosted_and_free():
    payload = _search("muse ember")
    row = _by_or(payload, "meta/muse-ember-1.1:free")
    assert row["route"] == "hosted"
    assert row["route_label"] == "hosted API"
    assert row["format"] == "API-only"
    assert row["open_weights"] is False
    assert row["free"] is True
    assert row["kind"] == "omni"
    assert row["input_modalities"] == ["text", "image", "video", "file", "audio"]
    assert "PDF" in row["modality_label"]
    assert "text out" in row["modality_label"]
    assert row["price"]["prompt"] == "0"
    assert row["price"]["completion"] == "0"
    assert row["price_label"] == "listed price: 0"
    assert row["notebook"] is None
    assert row["parameters"] is None
    assert row["gguf_file"] == ""
    blob = json.dumps(payload)
    assert "sk-" not in blob


def test_kimi_k3_1_pro_is_hosted_not_local_or_notebook():
    payload = _search("kimi", pipeline="image-text-to-text")
    api = _by_or(payload, "moonshotai/kimi-k3.1-pro")
    assert api["route"] == "hosted"
    assert api["route_label"] == "hosted API"
    assert api["free"] is False
    assert api["format"] != "API-only"
    assert api["open_weights"] is True
    assert api["hf_id"] == "moonshotai/Kimi-K3.1-Pro"
    assert api["kind"] == "vision-language"
    assert api["price"]["prompt"] == "0.000000253"
    assert api["price"]["completion"] == "0.0000081"
    assert "0.253" in api["price_label"]
    assert "8.1" in api["price_label"]
    assert api["notebook"] is None

    weights = _by_hf(payload, "moonshotai/Kimi-K3.1-Pro")
    recorded = SAMPLES["models"]["moonshotai/Kimi-K3.1-Pro"]
    assert weights["parameters"] == recorded["safetensors"]["total"]
    assert weights["parameters"] > classify.NOTEBOOK_MAX_PARAMS
    assert weights["route"] == "hosted"
    assert weights["route"] not in {"local", "notebook"}
    assert weights["format"] == "safetensors"
    assert weights["kind"] == "vision-language"
    assert weights["pipeline_tag"] == "image-text-to-text"
    assert weights["notebook"] is None
    assert "1.56 TB" in weights["size_label"]
    assert weights["gguf_file"] == ""

    mirror = _by_hf(payload, "DevQuasar/moonshotai.Kimi-K3.1-Pro-GGUF")
    assert mirror["route"] == "hosted"
    assert mirror["route"] != "local"
    assert "mmproj" not in (mirror.get("gguf_file") or "")
    assert mirror["notebook"] is None


def test_small_gguf_stays_local_and_safetensors_can_be_a_notebook():
    payload = _search("gemma", pipeline="any")
    gemma = _by_hf(payload, "unsloth/gemma-3-270m-it-GGUF")
    assert gemma["format"] == "gguf"
    assert gemma["kind"] == "text"
    assert gemma["route"] == "local"
    assert gemma["quant"] == "Q4_K_M"
    assert gemma["gguf_file"] == "gemma-3-270m-it-Q4_K_M.gguf"
    assert gemma["fit"] in {"fits", "tight"}
    assert gemma["approx_size_mb"] <= classify.LOCAL_GGUF_MAX_MB

    smol = _by_hf(payload, "HuggingFaceTB/SmolVLM-256M-Instruct")
    assert smol["format"] == "safetensors"
    assert smol["kind"] == "vision-language"
    assert smol["route"] == "notebook"
    assert smol["parameters"] == SAMPLES["models"]["HuggingFaceTB/SmolVLM-256M-Instruct"]["safetensors"]["total"]
    assert smol["parameters"] <= classify.NOTEBOOK_MAX_PARAMS
    snippet = smol["notebook"]["snippet"]
    assert "HuggingFaceTB/SmolVLM-256M-Instruct" in snippet
    assert "AutoModelForImageTextToText" in snippet

    text = _by_hf(payload, "HuggingFaceTB/SmolLM2-135M-Instruct")
    assert text["route"] == "notebook"
    assert text["kind"] == "text"
    assert "text-generation" in text["notebook"]["snippet"]
    assert "HuggingFaceTB/SmolLM2-135M-Instruct" in text["notebook"]["snippet"]

    video = _by_hf(payload, "OpenGVLab/VideoChat-Flash-Qwen2_5-2B_res448")
    assert video["pipeline_tag"] == "video-text-to-text"
    assert video["kind"] == "vision-language"
    assert video["route"] == "notebook"
    assert "AutoModelForImageTextToText" in video["notebook"]["snippet"]

    onnx = _by_hf(payload, "onnx-community/vit-base-patch16-224-ONNX")
    assert onnx["format"] == "onnx"
    assert onnx["parameters"] is None
    assert onnx["route"] == "notebook"
    assert "onnx" in onnx["notebook"]["snippet"].lower()

    mlx = _by_hf(payload, "mlx-community/parakeet-tdt-0.6b-v3")
    assert mlx["format"] == "mlx"
    assert mlx["route"] == "hosted"
    assert mlx["notebook"] is None

    huge = _by_hf(payload, "Qwen/Qwen2.5-VL-7B-Instruct")
    assert huge["route"] == "hosted"
    assert huge["parameters"] > classify.NOTEBOOK_MAX_PARAMS
    assert huge["notebook"] is None

    audio = _by_hf(payload, "Qwen/Qwen2-Audio-7B-Instruct")
    assert audio["kind"] == "audio"
    assert audio["route"] == "hosted"

    omni = _by_hf(payload, "google/gemma-4-E2B-it")
    assert omni["kind"] == "omni"
    assert omni["route"] == "hosted"

    bare = _by_hf(payload, "HuggingFaceM4/tiny-random-LlamaForCausalLM")
    assert bare["format"] == ""
    assert bare["parameters"] is None
    assert bare["route"] == "hosted"


def test_openrouter_query_does_not_pull_unrelated_free_models():
    payload = _search("muse ember")
    ids = [row.get("openrouter_id") for row in payload["results"] if row.get("openrouter_id")]
    assert "meta/muse-ember-1.1:free" in ids
    assert "~recursive/flint-latest:free" not in ids
    assert "moonshotai/kimi-k3.1-pro" not in ids


def test_discover_api_hides_the_key_and_says_to_add_one(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("HOSTED_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(hosted, "load_project_env", lambda: None)
    monkeypatch.setattr(discover, "fetch_json", _fetch)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
    app = create_app(
        settings=replace(
            Settings.from_env(),
            model_id=DEFAULT_MODEL_ID,
            model_revision=DEFAULT_MODEL_REVISION,
            model_task="image-classification",
            model_backend="timm",
            device="cpu",
            lazy_load=True,
            weights_dir=tmp_path / "weights",
        ),
        catalog_file=catalog,
    )
    client = app.test_client()
    response = client.get("/api/models/discover?q=muse+ember&format=any&pipeline=any")
    assert response.status_code == 200
    body = response.get_json()
    assert body["search_mode"] == "hub"
    assert body["hosted_key_set"] is False
    assert "OPENROUTER_API_KEY" in (body.get("hosted_key_hint") or "")
    muse = _by_or(body, "meta/muse-ember-1.1:free")
    assert muse["format"] == "API-only"
    blob = json.dumps(body)
    assert "token" not in body
    assert "api_key" not in body

    page = client.get("/").get_data(as_text=True)
    assert "Weight format" in page
    assert "image-text-to-text" in page
    assert "Add your key" in (Path(__file__).resolve().parents[1] / "static" / "js" / "models.js").read_text(
        encoding="utf-8"
    )


def test_unknown_format_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(discover, "fetch_json", _fetch)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
    app = create_app(
        settings=replace(
            Settings.from_env(),
            model_id=DEFAULT_MODEL_ID,
            model_revision=DEFAULT_MODEL_REVISION,
            lazy_load=True,
            weights_dir=tmp_path / "weights",
        ),
        catalog_file=catalog,
    )
    response = app.test_client().get("/api/models/discover?format=banana")
    assert response.status_code == 400
    assert "format" in response.get_json()["error"]
