"""Start the app with llama.cpp GPU layers.

The app calls ``llama_cpp.Llama(...)`` with a context length and a thread
count, and does not pass ``n_gpu_layers``. On a GPU machine that leaves the
GPU idle. This launcher sets ``n_gpu_layers`` from the environment, then
runs ``app.py``. It does not change the app.

    LLAMA_N_GPU_LAYERS=-1 python notebooks/launch_winter_book.py

``-1`` puts every layer on the GPU. ``0`` leaves the model on the CPU.
When the variable is unset, Llama is called exactly as the app calls it.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def install_gpu_layers(llama_module, layers: int):
    """Replace ``llama_module.Llama`` so later calls include ``n_gpu_layers``.

    The app imports ``Llama`` at load time (``from llama_cpp import Llama``),
    which reads this attribute. The wrapper calls the real class.
    """
    original = llama_module.Llama
    announced = False

    def Llama(*args, **kwargs):
        nonlocal announced
        kwargs.setdefault("n_gpu_layers", layers)
        if not announced:
            print(
                f"llama.cpp is loading the model with n_gpu_layers={kwargs['n_gpu_layers']}.",
                flush=True,
            )
            announced = True
        return original(*args, **kwargs)

    llama_module.Llama = Llama
    return Llama


def apply_gpu_layers_from_env() -> None:
    raw = os.environ.get("LLAMA_N_GPU_LAYERS", "").strip()
    if not raw:
        print("LLAMA_N_GPU_LAYERS is unset. The app will call Llama unchanged.", flush=True)
        return
    try:
        layers = int(raw)
    except ValueError:
        print(
            f"LLAMA_N_GPU_LAYERS={raw!r} is not a whole number. "
            "The app will call Llama unchanged.",
            flush=True,
        )
        return
    try:
        import llama_cpp
    except ImportError:
        print(
            "llama-cpp-python is not installed, so GPU layers were not applied. "
            "Install every package with: pip install -r requirements.txt. "
            "GGUF chat will not run until that is done. Other models can still use the model page.",
            flush=True,
        )
        return
    install_gpu_layers(llama_cpp, layers)
    print(f"GPU layers are set to {layers}.", flush=True)


def main() -> None:
    apply_gpu_layers_from_env()
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    # app.py imports modelwidget and firstbook from the repo root.
    sys.path.insert(0, str(repo))
    runpy.run_path(str(repo / "app.py"), run_name="__main__")


if __name__ == "__main__":
    main()
