"""The LingBot-Map notebook stays valid, and its calls match LingBot-Map v1."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from paths import PROJECT_ROOT

NOTEBOOK = PROJECT_ROOT / "notebooks" / "lingbot_map_session.ipynb"

# Argument names from LingBot-Map v1 at 62234bfd0c5fb0ea6e5b2b12910d3873e342a7e8,
# and huggingface_hub 2.4.0 hf_hub_download. The notebook must only pass these.
LINGBOT_ARGS = {
    "GCTStream": {
        "img_size", "patch_size", "embed_dim", "patch_embed", "pretrained_path",
        "disable_global_rope", "enable_camera", "enable_point", "enable_local_point",
        "enable_depth", "enable_track", "enable_normalize", "pred_normalization",
        "sliding_window_size", "num_frame_for_scale", "num_random_frames",
        "attend_to_special_tokens", "attend_to_scale_frames", "enable_stream_inference",
        "enable_3d_rope", "max_frame_num", "enable_camera_3d_rope", "camera_rope_theta",
        "use_scale_token", "kv_cache_sliding_window", "kv_cache_scale_frames",
        "kv_cache_cross_frame_special", "kv_cache_include_scale_frames",
        "kv_cache_camera_only", "use_sdpa", "use_gradient_checkpoint",
        "camera_num_iterations",
    },
    "inference_streaming": {
        "images", "num_scale_frames", "keyframe_interval", "output_device",
    },
    "load_and_preprocess_images": {
        "image_path_list", "fx", "fy", "cx", "cy", "mode", "image_size", "patch_size",
    },
    "predictions_to_glb": {
        "predictions", "conf_thres", "filter_by_frames", "mask_black_bg",
        "mask_white_bg", "show_cam", "mask_sky", "target_dir", "prediction_mode",
        "skyseg_model_path", "sky_mask_dir", "sky_mask_visualization_dir",
    },
    "PointCloudViewer": {
        "model", "state_args", "pc_list", "color_list", "conf_list", "cam_dict",
        "image_mask", "edge_color_list", "device", "port", "show_camera",
        "vis_threshold", "size", "downsample_factor", "point_size", "pred_dict",
        "init_conf_threshold", "use_point_map", "mask_sky", "image_folder",
        "sky_mask_dir", "sky_mask_visualization_dir", "depth_stride", "skyseg_model_path",
    },
    "postprocess": {"predictions", "images"},
    "prepare_for_visualization": {"predictions", "images"},
    "hf_hub_download": {
        "repo_id", "filename", "subfolder", "repo_type", "revision", "library_name",
        "library_version", "cache_dir", "local_dir", "user_agent", "force_download",
        "etag_timeout", "token", "local_files_only", "headers", "endpoint",
        "tqdm_class", "dry_run",
    },
}


def _notebook():
    data = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert data["cells"]
    return data


def _code(data):
    return "\n\n".join("".join(cell["source"]) for cell in data["cells"] if cell["cell_type"] == "code")


def _functions(data):
    found = {}
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                found[node.name] = ast.unparse(node)
    return found


def _load(functions, *names):
    source = "\n\n".join(functions[name] for name in names)
    namespace = {"np": np, "Path": Path}
    exec(source, namespace)
    return namespace


def test_notebook_json_and_cells_parse():
    data = _notebook()
    kinds = [cell["cell_type"] for cell in data["cells"]]
    assert kinds[0] == "markdown" and "walk-through" in "".join(data["cells"][0]["source"]).lower()
    for cell in data["cells"]:
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []


def test_notebook_stays_on_v1_and_inside_the_page():
    text = NOTEBOOK.read_text(encoding="utf-8").lower()
    code = _code(_notebook())
    assert "62234bfd0c5fb0ea6e5b2b12910d3873e342a7e8" in code
    assert "https://github.com/robbyant/lingbot-map.git" in text
    assert "lingbot-map-v2" not in text
    for banned in ("cloudflared", "ngrok", "localtunnel", "trycloudflare"):
        assert banned not in text
    for line in code.splitlines():
        lowered = line.lower()
        assert "import flashinfer" not in lowered
        if "pip" in lowered and "install" in lowered:
            assert "flashinfer" not in lowered
            assert "flash-attn" not in lowered
            assert "flash_attn" not in lowered
        assert "import flash_attn" not in lowered
    assert "use_sdpa=True" in code
    assert "torch.float16" in code
    assert "num_scale_frames=NUM_SCALE_FRAMES" in code or "num_scale_frames=2" in code
    assert "NUM_SCALE_FRAMES = 2" in code
    assert "CAMERA_NUM_ITERATIONS = 1" in code
    assert "OFFLOAD_TO_CPU = True" in code
    assert 'output_device=output_device' in code or "output_device=torch.device(\"cpu\")" in code
    assert "robbyant/lingbot-map" in code and "lingbot-map.pt" in code
    assert "JianyuanWang/skyseg" in code and "skyseg.onnx" in code
    assert "run_viser = False" in code
    assert "GPU T4 x2" in code
    assert "p100" not in text
    assert "sm_75" in code and "torch.cuda.get_arch_list" in code
    assert 'map_location="cpu"' in code
    assert "NUM_FRAMES = 100" in code
    assert "KV_CACHE_SLIDING_WINDOW = 64" in code
    assert "SystemExit" not in code
    assert "raise RuntimeError" in code
    for number in range(1, 10):
        assert f"step {number} of 9" in text
    assert "STREAMING = True" in code
    assert "mode=streaming" in code
    assert "inference_windowed" not in code
    assert "/kaggle/working" in code and "/content" in code
    assert "woodland" in text
    data = _notebook()
    code_cells = ["".join(cell["source"]) for cell in data["cells"] if cell["cell_type"] == "code"]
    assert "NUM_FRAMES = 100" in code_cells[0]
    assert "KV_CACHE_SLIDING_WINDOW = 64" in code_cells[0]
    assert "mark_step(1, 'Settings')" in code_cells[0]
    assert "SCENE = \"loop\"" in code_cells[0]
    assert "def runtime_paths" in code_cells[1]
    assert code_cells[0].index("STREAMING = True") < code_cells[0].index("NUM_FRAMES = 100")


def test_calls_use_v1_argument_names():
    data = _notebook()
    visitor_calls = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            else:
                name = None
            if name in LINGBOT_ARGS:
                visitor_calls.append((name, len(node.args), [kw.arg for kw in node.keywords if kw.arg]))
            self.generic_visit(node)

    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            Visitor().visit(ast.parse("".join(cell["source"])))

    seen = {name for name, _, _ in visitor_calls}
    assert seen == set(LINGBOT_ARGS)
    for name, npos, keywords in visitor_calls:
        allowed = LINGBOT_ARGS[name]
        assert npos <= len(allowed), name
        assert set(keywords) <= allowed, (name, set(keywords) - allowed)


def test_frame_cap_keyframe_rule_and_preview_thinning(tmp_path):
    functions = _functions(_notebook())
    ns = _load(
        functions,
        "take_frames",
        "list_image_files",
        "as_bool",
        "uploaded_files",
        "keyframe_interval_for",
        "thin_predictions",
        "subsample_points",
        "gpu_block_reason",
        "runtime_paths",
    )
    paths = [f"f{i:03d}.png" for i in range(10)]
    assert ns["take_frames"](paths, 1, 300) == paths
    assert ns["take_frames"](paths, 2, 3) == ["f000.png", "f002.png", "f004.png"]
    assert ns["keyframe_interval_for"](300) == 1
    assert ns["keyframe_interval_for"](320) == 1
    assert ns["keyframe_interval_for"](321) == 2
    assert ns["keyframe_interval_for"](640) == 2
    assert ns["keyframe_interval_for"](641) == 3
    assert ns["as_bool"]("YES") is True and ns["as_bool"](False) is False

    folder = tmp_path / "frames"
    folder.mkdir()
    (folder / "b.png").write_bytes(b"b")
    (folder / "a.jpg").write_bytes(b"a")
    (folder / "note.txt").write_text("no", encoding="utf-8")
    listed = [path.name for path in ns["list_image_files"](folder)]
    assert listed == ["a.jpg", "b.png"]

    payload = {"clip.mp4": {"content": b"abc", "name": "ignored"}}
    assert ns["uploaded_files"](payload) == [("clip.mp4", b"abc")]

    class Upload:
        def __init__(self):
            self.name = "walk.mov"
            self.content = b"xyz"

    assert ns["uploaded_files"]((Upload(),)) == [("walk.mov", b"xyz")]

    images = np.zeros((2, 3, 8, 6), dtype=np.float32)
    depth = np.ones((2, 8, 6, 1), dtype=np.float32)
    intrinsic = np.zeros((2, 3, 3), dtype=np.float32)
    intrinsic[:, 0, 0] = 80
    intrinsic[:, 1, 1] = 40
    intrinsic[:, 0, 2] = 30
    intrinsic[:, 1, 2] = 20
    extrinsic = np.zeros((2, 3, 4), dtype=np.float32)
    thin = ns["thin_predictions"](
        {"images": images, "depth": depth, "intrinsic": intrinsic, "extrinsic": extrinsic},
        2,
    )
    assert thin["images"].shape == (2, 3, 4, 3)
    assert thin["depth"].shape == (2, 4, 3, 1)
    assert thin["intrinsic"][0, 0, 0] == 40
    assert thin["intrinsic"][0, 0, 2] == 15
    assert thin["extrinsic"].shape == extrinsic.shape
    kept, colors = ns["subsample_points"](np.arange(6).reshape(3, 2), np.arange(6).reshape(3, 2), 2, seed=0)
    assert len(kept) == 2 and len(colors) == 2

    reason = ns["gpu_block_reason"]([])
    assert "GPU T4 x2" in reason and "T4 GPU" in reason
    assert "Kaggle" in reason
    assert ns["gpu_block_reason"](["Tesla P100-PCIE-16GB"]) is None
    assert ns["gpu_block_reason"](["Tesla T4"]) is None
    kind, work = ns["runtime_paths"]("/kaggle/working", "/content", "/tmp")
    assert kind == "kaggle" and str(work) == "/kaggle/working"
    kind, work = ns["runtime_paths"](None, "/content", "/tmp")
    assert kind == "colab" and str(work) == "/content"
    kind, work = ns["runtime_paths"](None, None, "/tmp")
    assert kind == "local" and str(work) == "/tmp"


def test_memory_window_plan_and_result_line():
    functions = _functions(_notebook())
    ns = _load(functions, "window_plan", "is_cuda_oom", "format_result", "keyframe_interval_for")
    assert ns["window_plan"](64) == [64, 32, 16]
    assert ns["window_plan"](32) == [32, 16]
    assert ns["window_plan"](16) == [16]
    assert ns["window_plan"](48) == [48, 32, 16]
    assert ns["window_plan"](8) == [8]
    assert ns["keyframe_interval_for"](20) == 1

    class OutOfMemoryError(RuntimeError):
        pass

    assert ns["is_cuda_oom"](OutOfMemoryError("allocator")) is True
    assert ns["is_cuda_oom"](RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")) is True
    assert ns["is_cuda_oom"](RuntimeError("out of memory")) is False
    line = ns["format_result"]("Tesla T4", 20, 32, 8.1, 0.5)
    assert line == "RESULT: GPU=Tesla T4 mode=streaming frames=20 window=32 peak_GB=8.10 s_per_frame=0.50"
    measured = ns["format_result"]("Tesla T4", 20, 32, 5.14, 0.43)
    assert measured == "RESULT: GPU=Tesla T4 mode=streaming frames=20 window=32 peak_GB=5.14 s_per_frame=0.43"
    retried = ns["format_result"]("Tesla T4", 100, 32, 6, 0.5)
    assert "window=32" in retried and "frames=100" in retried


def test_step_checklist_ram_and_settings_bounds():
    functions = _functions(_notebook())
    ns = _load(
        functions,
        "mark_step",
        "steps_checklist",
        "cpu_ram_gb_for_frames",
        "_as_int",
        "stop",
    )
    ns["STEPS_DONE"] = []
    ns["mark_step"](1, "Settings", echo=False)
    ns["mark_step"](1, "Settings", echo=False)
    assert ns["STEPS_DONE"] == ["STEP 1 of 9 done: Settings"]
    ns["mark_step"](6, "Build the map", echo=False)
    lines, missing = ns["steps_checklist"](ns["STEPS_DONE"])
    assert lines[0] == "Step 1 of 9, Settings: done"
    assert lines[5] == "Step 6 of 9, Build the map: done"
    assert lines[1] == "Step 2 of 9, Check the GPU: not done"
    assert "Step 2 (Check the GPU)" in missing
    assert "Step 1 (Settings)" not in missing
    assert len(lines) == 9

    one = 12 * 518 * 518 * 4 / (1024 ** 3)
    assert abs(ns["cpu_ram_gb_for_frames"](1) - one) < 1e-12
    assert ns["cpu_ram_gb_for_frames"](100) < 2
    assert ns["cpu_ram_gb_for_frames"](1200) > 12
    assert ns["_as_int"]("NUM_FRAMES", 100, 4, 2000) == 100
    assert ns["_as_int"]("KV_CACHE_SLIDING_WINDOW", "64", 1, 1024) == 64
    try:
        ns["_as_int"]("NUM_FRAMES", 2, 4, 2000)
    except RuntimeError as exc:
        assert "between 4 and 2000" in str(exc)
    else:
        raise AssertionError("a picture cap of 2 should stop the settings cell")
