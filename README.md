# Model widget template

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/galasfoundry/ModelWidgetTemplate/blob/main/notebooks/winter_book_sandbox.ipynb)

> **The First Book.** This repo is also the base of *The First Book*, a
> UK maps, how-to video, guides and local-model library for a 4 GB
> laptop. After setup, maps, videos, guides and the small local models stay
> on the machine. An optional hosted chat on the Models page can call a large
> model over the internet when you give it an API key. Open http://127.0.0.1:5000/home after `python app.py`. For a map to
> look at, run `python scripts/fetch_demo_map.py` once while online, then open
> http://127.0.0.1:5000/maps . For videos, open
> http://127.0.0.1:5000/videos . The twelve original explainers (001 to 012)
> are listed there in branches. Online, they stream from the GitHub release
> `episodes-v1`.
> Download an episode, or use Download library, to keep a copy on the computer.
> That copy keeps playing with no network. The video files are not in git.
> See [docs/REMOTE_VIDEO_LIBRARY.md](docs/REMOTE_VIDEO_LIBRARY.md).
> `python scripts/fetch_videos.py` is still the fallback for the Creative
> Commons YouTube videos (`pip install yt-dlp`, about 290 MB at 360p; credits in
> [library/videos/README.md](library/videos/README.md)). Content goes
> in `library/` (maps, videos, guides); see
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the layout, routes, how to
> add map packs and videos, the roadmap and known issues (including the
> pending UI fixes on the model picker page).

A small Flask app that loads one Hugging Face model and serves it as a local web page plus a JSON API. Clone it, set a repo id in `config/.env`, run one weight install, and open the page.

Paths are resolved from the project root (the folder that contains `app.py`), not from the working directory and not from any one computer. The layout follows the same rules as [woodsapp](https://github.com/galasfoundry/woodsapp): a project-relative `.env`, `hf_hub_download` into `weights/` at a pinned revision, and `install_weights.py` for the first download.

The shipped default is `timm/mobilenetv3_small_100.lamb_in1k` (MobileNetV3-Small, 2.5M parameters, about 10 MB). It classifies ImageNet images on CPU.

## Try a model

You can try a Hugging Face model in this app without installing anything on your own computer. Colab lends you a free GPU for the session.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/galasfoundry/ModelWidgetTemplate/blob/main/notebooks/winter_book_sandbox.ipynb)

1. Open the link above.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Fill in the model box. The notebook lists models that fit that GPU. The box already contains a small one.
4. Choose **Runtime > Run all**.
5. Click the app link the notebook prints.

That link opens The First Book. The chat page runs a GGUF chat model (one packed file). Other Hugging Face models, such as an ordinary text model, a picture model, or a classifier, open on the model page instead. The same notebook runs on Kaggle: turn on a T4 GPU, run all cells, and open the link it prints. On Kaggle that link is public until you stop the app.

Leave the last cell's "stop the app" box unticked while you use the link. When you are finished, tick it and run that cell. Tick "delete the downloaded model" in the same cell if you also want the file removed.

To turn a walk-through video into a 3D map, see [Make a 3D map from a video](#make-a-3d-map-from-a-video).

## Make a 3D map from a video

This session turns a short walk you film into a 3D point cloud. It uses LingBot-Map version 1 (Apache-2.0). It does not run on the 4 GB laptop. Open it on Kaggle. Choose **Settings > Accelerator > GPU T4 x2** and turn **Internet** on. The map uses one of the two T4s. A free Colab T4 is the other route.

Internet has to be on, because the notebook downloads the model (about 4.6 GB).

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/galasfoundry/ModelWidgetTemplate/blob/main/notebooks/lingbot_map_session.ipynb)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/galasfoundry/ModelWidgetTemplate/blob/main/notebooks/lingbot_map_session.ipynb)

1. Open the Kaggle badge. If that badge does not open the notebook, use **File > Import Notebook** and paste this address: `https://github.com/galasfoundry/ModelWidgetTemplate/blob/main/notebooks/lingbot_map_session.ipynb`
2. Choose **Settings > Accelerator > GPU T4 x2** and turn **Internet** on.
3. Choose **Run all**.
4. Wait for the 3D view. A boxed line that starts with `RESULT:` is printed at the end of the build and again at the bottom of the notebook. Copy that line and send it back.

The first cell is the only one to change. It shows streaming mode on (that is the mode the notebook already ran), 20 pictures, and a memory window of 32. For a longer walk, change **NUM_FRAMES** there and choose **Run all** again.

On Colab, if you are not on Kaggle: choose **Runtime > Change runtime type > T4 GPU**, then **Run all**.

The notebook includes three short example walks (a loop, a courthouse, and a university). The loop is the shortest, and it is the default. You can also give it your own video. The map stays in that session. It is not copied into the maps on the laptop.

The same idea, later, is to map a patch of woodland from a walk-through video, and then let a picture classifier name what the camera saw. This session only builds the 3D map.

Peak GPU memory and seconds per frame are not known until the notebook runs on a T4. The `RESULT:` line is that measurement. Any memory or speed figure written before it is an estimate.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate it (`source .venv/bin/activate` on macOS and Linux, `.venv\Scripts\activate` on Windows), then install the pins in `requirements.txt`:

```bash
pip install -r requirements.txt
```

On a machine with no NVIDIA GPU, including a 4 GB laptop, install the CPU build of PyTorch first so pip does not fetch a multi-gigabyte CUDA wheel. `torch==2.6.0` and `torchvision==0.21.0` are the same versions either way:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

If the second command tries to replace the CPU build, the CPU wheels are already enough and the rest of the file can be installed around them.

Fetch the weights:

```bash
python install_weights.py
```

That command reads `config/.env`, then a project-root `.env` if you have one. With neither file it downloads the default MobileNet snapshot:

```text
weights/models--timm--mobilenetv3_small_100.lamb_in1k/snapshots/76b303ec28c466e9df37f4745dfb7aef20ab87ae/
```

An existing copy is reused, in this order, and nothing is downloaded:

- `MODEL_WEIGHTS`, when it is set (a checkpoint file, a snapshot directory, or a folder that contains the snapshot tree). A missing override stops the install.
- The pinned revision under `weights/`.
- The same revision in the local Hugging Face cache (`HF_HOME` / `HUGGINGFACE_HUB_CACHE`, otherwise `~/.cache/huggingface/hub`). A branch name such as `main` is followed through the cache `refs` file.
- Any other snapshot of this same repo already on disk. The pinned revision is preferred.

Starting the app downloads the same way if the snapshot is still missing:

```bash
python app.py
```

Then open http://127.0.0.1:5000/ . The first prediction loads the module when `LAZY_LOAD=1` (the default). `LAZY_LOAD=0` loads it before the server listens.

`python app.py` and `python install_weights.py` can be run from any working directory. Pass the path to the script if the shell is somewhere else.

## Swap the model

Copy the example and edit the four `MODEL_*` lines:

```bash
cp config/.env.example config/.env
```

`config/.env` is the file to keep. A root `.env` fills in any keys that `config/.env` did not set. Shell exports win over both. Do not commit either `.env`.

| Variable | Default | What it does |
| --- | --- | --- |
| `MODEL_ID` | `timm/mobilenetv3_small_100.lamb_in1k` | Hugging Face repo id |
| `MODEL_REVISION` | `76b303ec28c466e9df37f4745dfb7aef20ab87ae` | Commit SHA. Empty resolves the repo's current default and prints the SHA to pin |
| `MODEL_TASK` | `image-classification` | `image-classification`, `text-generation`, or `text-classification` |
| `MODEL_BACKEND` | `timm` for a `timm/` image repo, otherwise `transformers` | `timm`, `transformers`, or `auto` |
| `DEVICE` | `auto` | `auto` (CUDA, then MPS, then CPU), or `cpu`, `cuda`, `mps` |
| `TORCH_DTYPE` | `float32` | `float32`, `float16`, or `bfloat16` |
| `ALLOW_CPU_HALF` | `0` | Keep float16 or bfloat16 when the device is CPU |
| `LOW_CPU_MEM_USAGE` | `1` | Pass `low_cpu_mem_usage` into transformers `from_pretrained` |
| `LAZY_LOAD` | `1` | Load on the first request |
| `TOP_K` | `5` | Classes returned for classifiers |
| `MAX_NEW_TOKENS` | `40` | Tokens appended by `/api/predict` |
| `CHAT_MAX_TOKENS` | `384` | Tokens appended by the `/chat` page |
| `LLAMA_N_CTX` | `2048` | Context length for GGUF chat models |
| `MAX_INPUT_CHARS` | `4000` | Longest prompt accepted |
| `MAX_UPLOAD_MB` | `8` | Largest image upload |
| `TORCH_NUM_THREADS` | unset | Cap PyTorch CPU threads |
| `HOST` / `PORT` | `127.0.0.1` / `5000` | Bind address |
| `WEIGHTS_DIR` | `weights` | Where downloads are stored |
| `MODEL_WEIGHTS` | unset | Use this file or directory and do not download |
| `LABEL_MAP_PATH` | unset | Optional class-name JSON. A 1000-way timm head uses ImageNet-1k names |
| `HF_HOME` / `HUGGINGFACE_HUB_CACHE` | the default hub cache | Extra place to reuse a snapshot |
| `HF_TOKEN` | unset | Token for a gated or private repo. Also the key for hosted chat when `HOSTED_BASE_URL` is Hugging Face Inference Providers. It is not sent to OpenRouter |
| `OPENROUTER_API_KEY` | unset | Key for hosted chat. See [Hosted chat](#hosted-chat-models-that-will-not-fit). Not committed |
| `HOSTED_API_KEY` | unset | Same role as `OPENROUTER_API_KEY`, and the key used for a custom `HOSTED_BASE_URL` |
| `HOSTED_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible base. Moonshot or `https://router.huggingface.co/v1` are the other two this app knows |
| `MOONSHOT_API_KEY` | unset | Key used only when `HOSTED_BASE_URL` points at Moonshot |
| `HOSTED_MODEL` | `openrouter/free` | Hosted model id. The default stays on OpenRouter's free list |

After editing the repo id, run `python install_weights.py` again. The page asks `/api/info` and shows an image upload or a text box to match the task.

Presets with pinned revisions are commented in `config/.env.example`:

- `google/mobilenet_v2_1.0_224` at `75e607b00aeae1297cc89d026a118bce012f5c5a`, image classification through transformers, about 14 MB.
- `roneneldan/TinyStories-1M` at `77f1b168e219585646439073245fe87e56b3023e`, text generation, a few MB. The prose is simple. It is a real language model, small enough to load beside the browser on a 4 GB machine.
- `Facececersek/bedrock-sentiment-tiny` at `16175109a6e476cee0c388d2aac37429ecf964dd`, text classification, about 17 MB. It is a 2-layer BERT fine-tuned for positive or negative sentiment. For a stronger SST-2 model, use `distilbert/distilbert-base-uncased-finetuned-sst-2-english` at `714eb0fa89d2f80546fda750413ed43d93601a13` (about 260 MB).
- `timm/vit_large_patch14_clip_336.laion2b_ft_augreg_inat21` at `72a53b6ad40843f079d85b2ee315f5fb222e2f0f`, the woodsapp ViT-L checkpoint, about 1.2 GB. Set `LABEL_MAP_PATH` to a 10,000-class JSON map or the results are `class_0`, `class_1`, and so on.

`LABEL_MAP_PATH` accepts three JSON shapes:

```json
["tench", "goldfish"]
```

```json
{"0": "tench", "1": {"name": "goldfish", "description": "a fish"}}
```

```json
{"label_map": {"0": {"name": "Oak", "description": "Quercus"}}}
```

The third shape is the woodsapp app-config object. Descriptions are returned on each result row and shown under the label.

## Downloading models

Models download from Hugging Face **into this project's `weights/` folder**
(`weights/models--<org>--<name>/snapshots/<revision>/`), once, while online.
After that the app uses them with no internet. Nothing downloads at start-up:
until you download a model (or run a first prediction), `weights/` stays empty.

**Easiest on a laptop: the command line.**

```bash
python scripts/download_models.py --list                  # catalog, sizes, what is on disk
python scripts/download_models.py mobilenetv3-small gemma-3-270m-it-gguf
python scripts/download_models.py --all --dry-run         # what --all would fetch
python scripts/download_models.py --all                   # everything that fits this machine
```

To grab a model that is not in the curated list, search Hugging Face for GGUF chat models that fit this machine (a previous search is cached and still shows when you are offline):

```bash
python scripts/discover_models.py --q "llama 3.2 1b instruct"
python scripts/discover_models.py --q "llama 3.2 1b instruct" --add 1
python scripts/download_models.py user-llama-3-2-1b-instruct-q4-k-m
```

Picks are written to `config/models_user.json` (gitignored), never to the curated catalog. The same GGUF search is what you get from the command above when you do not pass `--format` or `--pipeline`. Gated repos are skipped unless `HF_TOKEN` is set.

### Routes on the Models page

**Discover** on the Models page can list more than GGUF. Leave **Weight format** and **Pipeline** on Any, or narrow them. The pipelines include `text-generation`, `image-text-to-text`, `any-to-any`, `audio-text-to-text`, and `video-text-to-text`. Each row has a `format` (how the weights are packaged) and a `kind` (the modality: text, vision-language, audio, vision, or omni). A size is shown only when the Hub or OpenRouter published one. A name like "7B" is not turned into a number.

| Route | When | What you do |
| --- | --- | --- |
| local | One GGUF file at or under **1000 MB**. That file's estimated RAM (size × 1.5 + 700 MB) is about 2.2 GB, under the line where a 4 GB laptop is marked "won't fit". | **Add to catalog**, then download, same as before. |
| notebook | safetensors or ONNX at or under **4 billion parameters** when the Hub publishes `safetensors.total` (about 8 GB in float16, so it fits a free 16 GB T4 with some room). If there is no parameter count, the whole repo must be at or under **8192 MB**. | Copy the snippet. The model id is already filled in. Paste it into a Kaggle or Colab notebook with a T4 GPU. Vision and video models use `AutoModelForImageTextToText`. Text models use a transformers pipeline. |
| hosted API | Bigger than those limits, MLX (Apple silicon), no GGUF / safetensors / ONNX weights, or an OpenRouter model. Format **API-only** means OpenRouter lists no open weights, so the model never appears in a Hugging Face weight search. | **Try hosted**. If no key is saved, the row says to add one. No completion is sent until you open hosted chat and press Send. |

An id ending in `:free` gets a free badge. The listed price is the provider's per-token price (shown per million tokens). OpenRouter's public model list is merged into the search. It does not need a key to list. Two rows you can try:

- `meta/muse-ember-1.1:free` is API-only (closed weights): text, image, video, audio, and PDF in, text out. It is free on OpenRouter until 16 Dec 2026. Without credits the cap is about 20 requests a minute and 50 a day. It needs an OpenRouter key (free sign-up). It does not need a Hugging Face repo.
- `moonshotai/kimi-k3.1-pro` is the hosted id for the Hub repo `moonshotai/Kimi-K3.1-Pro` (`image-text-to-text`). The recorded Hub record lists 2,780,110,363,392 parameters and 1,561,355,732,732 bytes (1.56 TB). That is far past both the laptop and the free T4, so the route is hosted API, never local or a notebook. OpenRouter's price for this id is not zero: it is paid-only. A public GGUF mirror's files are split shards of about 10 GB plus a projector file; those are not offered as the local model.

```bash
python scripts/discover_models.py --q "smolvlm" --format any --pipeline image-text-to-text
```

It shows progress, skips anything already on disk without going online, and
can simply be run again after an interruption. GGUF chat models fetch **one**
quantised file (e.g. `gemma-3-270m-it-Q4_K_M.gguf`, ~253 MB), not the whole
repo.

**From the page.** Each model under **Models** has a **Download** button. The
download runs in the background (one at a time); its progress shows under the
model and nothing else is blocked. When it is on disk, **Use this model**
switches to it. The same thing over HTTP:

```bash
curl -X POST http://127.0.0.1:5000/api/models/gemma-3-270m-it-gguf/download   # 202, starts a job
curl http://127.0.0.1:5000/api/models/gemma-3-270m-it-gguf/status             # queued/downloading/done/error, bytes, %
curl http://127.0.0.1:5000/api/models/downloads                               # every job
```

**Chat models (GGUF).** Catalog entries with `"status": "downloadable"` and
`"backend": "llama_cpp"` (Gemma 3 270M, SmolLM2 360M, Qwen2.5 0.5B, Llama 3.2
1B) always download. Using them needs llama.cpp's Python binding; a prebuilt
CPU wheel avoids compiling:

```bash
pip install llama-cpp-python --prefer-binary \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Then **Use this model** works and `config/.env` gets `MODEL_FILE=<the .gguf>`
alongside the other `MODEL_*` keys. Open http://127.0.0.1:5000/chat for a
streaming chat page (history in the session, Stop and Clear, a short First
Book system prompt, the model's own chat template). `CHAT_MAX_TOKENS`
(default 384) sets the chat reply length; `/api/predict` still uses
`MAX_NEW_TOKENS` (default 40). `LLAMA_N_CTX` (default 2048) is the context;
old turns are dropped when a conversation would overflow it. On a 4 GB
laptop the 270M-500M models are comfortable; Llama 3.2 1B (~808 MB) works
but shows a warning: close other apps first.

**Audio classifiers (ONNX).** The Models page also lists Nocmig for WildSonic,
a night-flight bird-call model (about 25 MB, 431 European and UK labels). It
does not replace the picture or chat model. Download it like the others, then
use the audio card on the same page: choose a WAV (or an mp3, ogg or flac the
browser can play), or record a short clip, and press Classify. You get the
strongest labels, and the time in the clip where each one peaked. The card
states the licence: CC BY-NC-SA 4.0, non-commercial use only, share-alike. It
is an unofficial conversion of Chirpity's Nocmig model and is not endorsed by
the original author.

Running it needs the CPU build of ONNX Runtime. The app and the GGUF chat
models still work without it; the card tells you so. Install it with the
other optional packages, or on its own:

```bash
pip install -r requirements-optional.txt
```

```bash
pip install onnxruntime
```

There is no GPU step. On a 4 GB laptop the model file is about 25 MB; the
pack estimates about 300 MB of memory and about 48 ms for each 3-second slice.

### Troubleshooting downloads

| Symptom | Cause and fix |
| --- | --- |
| "HF_HUB_OFFLINE is set" | `HF_HUB_OFFLINE=1` (or `TRANSFORMERS_OFFLINE=1`) blocks all downloads. Unset it while downloading; set it again afterwards if you like. |
| "MODEL_WEIGHTS is set, so switching is turned off" | `MODEL_WEIGHTS` in the shell, `config/.env` or `.env` pins one checkpoint. Downloads still work; remove it to switch models. |
| "Not enough disk space" | The download needs its size plus 10% free in `weights/`. Free space, or move `weights/` with `WEIGHTS_DIR=/path/on/bigger/disk`. |
| "check the internet connection" | No network, DNS, or a proxy. Behind a proxy, export `HTTPS_PROXY=http://host:port` before starting the app or the script. |
| Download stopped half-way | Run it again. Leftover `*.incomplete` files older than a minute are removed first. With huggingface_hub 2.x the interrupted file restarts from zero (its Xet transfer does not resume a file), but finished files are kept. |
| "401/403" or "gated" | That repo needs a Hugging Face account token: put `HF_TOKEN=...` in `config/.env`. The shipped catalog only uses public repos. |
| GGUF model "cannot run here: backend 'llama_cpp' is not installed" | Install `llama-cpp-python` as above. The file is already downloaded. |
| Files also in `~/.cache/huggingface` | Earlier versions or other tools may have used the global cache. This app reads both but downloads only into `weights/`. |

## Hosted chat (models that will not fit)

A 4 GB laptop cannot run a large model. The Models page can still let you
talk to one through [OpenRouter](https://openrouter.ai). The conversation is
sent to their servers. Maps, videos, guides and the small local models stay
on this machine.

The laptop does not send a chat to Kaggle or Colab. Those sites give a free
GPU only inside a notebook you run by hand, and they do not give this app an
address it can send a chat message to. To run the app itself on that free
GPU, use [Try a model](#try-a-model). Hugging Face's own router needs paid
credits on a free account (a PRO plan is about $9 a month and includes about
$2 of credits). OpenRouter gives you a key with no credit card, and a free
router that picks a model that is free to call.

### Set it up

1. Open https://openrouter.ai/keys and create a key. The free models do not need a credit card.
2. Put the key in one place, and do not commit it:
   - In `config/.env` (copy `config/.env.example` if you do not have that file yet), add a line `OPENROUTER_API_KEY=sk-or-...`
   - Or copy `config/hosted.example.json` to `config/hosted.local.json` and set `api_key`. That name is in `.gitignore`.
3. A key in the environment wins over the JSON file. `HOSTED_MODEL` is optional. The default is `openrouter/free`, which stays on the free list. `base_url` in that JSON file, or `HOSTED_BASE_URL`, switches the same chat to another OpenAI-compatible endpoint. Moonshot uses `MOONSHOT_API_KEY`. Hugging Face Inference Providers use `HF_TOKEN`. Neither of those is read when the base URL is still OpenRouter.
4. Restart `python app.py` if it was already running when you edited `config/.env`.
5. Open http://127.0.0.1:5000/ and use **Open hosted chat**, or search under **Discover** and press **Try hosted** on a model marked "won't fit".

If the key is missing, the chat page says so and does not crash. If OpenRouter does not serve that Hugging Face repo (most GGUF files are only a download, not a hosted model), the page says so and offers the general free chat instead.

### Limits

Free models are about 20 requests a minute and 50 a day. After the account has bought at least $10 of credits, the daily cap is about 1,000. A failed try still counts. The free model list changes, and a busy model can refuse a request even when your own cap is left. A model that is not on the free list can charge the credits on the key. The exact GGUF file from Hugging Face is not what runs: the app asks OpenRouter for a matching hosted model, or for the free router when there is no match.

## Pick a model from the page

`config/models_catalog.json` is a small offline catalog of public models that fit a low-resource machine (set `MODELS_CATALOG_PATH` to use another file). The page lists the ones this machine can run under **Models**, and `GET /api/models` returns the same data.

Each entry is checked against this machine before it is offered:

- `min_ram_gb` against total RAM (10% slack, since a "2 GB" machine reports a little under 2 GiB),
- `approx_size_mb` against free disk at `weights/` (twice the size, skipped when the snapshot is already there),
- the backend (`timm`, `transformers`, `llama_cpp` or `onnxruntime`) is importable. Picture, text and GGUF models also need a registered adapter. An ONNX audio model runs from its own card instead. A missing backend only stops *using* a model; it can still be downloaded.

RAM and disk come from `psutil` when it is installed (`pip install -r requirements-optional.txt`). Without it, Linux reads `/proc/meminfo` and disk space comes from `shutil.disk_usage`. CUDA is reported from `torch.cuda.is_available()`.

Choosing a model (`POST /api/models/select` with `{"id": "<catalog id>"}`):

1. reuses the exact pinned snapshot when it is already under `weights/` or in the Hugging Face cache, so it works with no network,
2. otherwise downloads it first (the page offers **Download** separately, see [Downloading models](#downloading-models); select refuses with 409 while that model's background download is still running),
3. loads it in a fresh `ModelService` and switches the page and `/api/predict` to it,
4. writes `MODEL_ID`, `MODEL_REVISION`, `MODEL_TASK`, `MODEL_BACKEND` and `MODEL_FILE` (GGUF only, otherwise empty) to `config/.env` (other lines are kept), so the next start uses the same model.

If the download or the load fails, the error is shown, nothing is written, and the previous model stays active. Selection is turned off while `MODEL_WEIGHTS` is set. Shell exports still beat `config/.env`, and the response warns when one would.

## API

`GET /api/health` returns `{"status": "ok"}`.

`GET /api/info` returns the configured repo, task, backend, device, dtype, and whether the module is loaded. The page uses this to choose an image input or a text input.

`GET /api/models` returns the catalog filtered for this machine: `models` (can run here), `excluded` (with `reasons`), `capabilities`, `active`, and `installed` (catalog ids whose pinned snapshot is on disk).

`POST /api/models/<id>/download` starts a background download into `weights/` and returns 202 with the job (200 if already on disk, 404 unknown id, 409 planned or too big for this machine). `GET /api/models/<id>/status` returns that job: `state` (`idle`, `queued`, `downloading`, `done`, `error`), `bytes_done`, `bytes_total`, `percent`, `current_file`, `message`, `error`, `installed`, `snapshot`. `GET /api/models/downloads` lists every job and how many are active. Rows in `GET /api/models` also carry `downloadable`, `warnings` and their `download` job.

`POST /api/models/select` switches to a catalog model, as described above. Errors are 404 for an unknown id, 409 when it cannot run here, when it is an ONNX audio model (use the audio card instead), or `MODEL_WEIGHTS` is set, 502 when it is missing and cannot be downloaded, and 500 when it will not load.

`POST /api/models/<id>/classify-audio` scores a WAV sent as the `audio` file. Optional form field `top_n` (1 to 50, default 5) is how many labels come back. The reply has `results` (label, score, and `peak_start_s` for the window where that label was strongest), `windows`, `scores_shape` and `activation`. Status 503 means onnxruntime is not installed, 409 means the model is not downloaded yet or the file hash does not match, and 400 means the clip could not be read.

`POST /api/predict` runs the model.

```bash
curl -s -F "image=@photo.jpg" http://127.0.0.1:5000/api/predict
```

```bash
curl -s -H "Content-Type: application/json" \
  -d '{"text":"Once upon a time"}' \
  http://127.0.0.1:5000/api/predict
```

A classifier response looks like this:

```json
{
  "model_id": "timm/mobilenetv3_small_100.lamb_in1k",
  "task": "image-classification",
  "backend": "timm",
  "device": "cpu",
  "dtype": "float32",
  "results": [
    {"label": "goldfish", "score": 0.42, "rank": 1}
  ]
}
```

A generator returns the full decoded string in `text` and again as `results[0].text`. Errors are JSON, with status 400 for a bad upload or an empty prompt and 500 when the model itself fails. The server log keeps the traceback.

## Add a task adapter

Adapters live in `modelwidget/adapters/`. Each one is a class with `load` and `predict`, registered for a task name and a backend name.

1. Add `modelwidget/adapters/my_task.py`:

```python
from pathlib import Path

import torch

from modelwidget.adapters.base import ModelAdapter, register


@register("my-task", "transformers")
class MyTaskAdapter(ModelAdapter):
    input_kind = "text"  # or "image"

    def __init__(self, settings, snapshot: Path):
        self.settings = settings
        self.snapshot = Path(snapshot)
        self.model = None

    def load(self, *, device: str, dtype: torch.dtype) -> None:
        # Read files only from self.snapshot. local_files_only=True keeps
        # the process off the network after install_weights.py has run.
        ...

    def predict(self, *, image=None, text: str | None = None) -> dict:
        return {
            "results": [{"label": "example", "score": 1.0, "rank": 1}],
            "text": None,
        }
```

2. Import the class from `modelwidget/adapters/__init__.py` so the `@register` decorator runs.
3. Set `MODEL_TASK=my-task` and `MODEL_BACKEND=transformers` in `config/.env`.

`input_kind` chooses the form. `"image"` sends a multipart file field named `image`. `"text"` sends JSON `{"text": "..."}`. `predict` returns `results` (a list of `{label, score, rank}`, plus optional `description` or `text`) and a top-level `text` field for generation.

`ModelService` in `modelwidget/service.py` calls `ensure_weights`, then `load`, then `predict`. A lock serializes those calls so two browser requests cannot load two copies. The page and `/api/predict` both go through that service.

The timm image adapter reads `architecture`, `num_classes`, and `pretrained_cfg` from the snapshot `config.json`, builds the module with `pretrained=False`, and loads `model.safetensors` (or `pytorch_model.bin` when that is all the repo published). Normalization and crop come from `pretrained_cfg`. The transformers adapters call `from_pretrained` on the snapshot directory with `low_cpu_mem_usage`.

## Hardware

PyTorch is the part that uses memory. The default MobileNet weights are about 10 MB. On a 4 GB laptop the practical setup is the CPU wheel above, `DEVICE=auto` or `DEVICE=cpu`, `TORCH_DTYPE=float32`, and `LAZY_LOAD=1`. `TORCH_NUM_THREADS=2` keeps the runtime from starting one thread per core. An enlarged swap file gives the first load somewhere to spill, the same way a larger vision model already needs it.

`LOW_CPU_MEM_USAGE=1` asks transformers to stream the checkpoint into the module. The timm loader reads safetensors onto CPU and only then moves the module, so a second full copy is not kept on GPU during the read.

`TORCH_DTYPE=float16` (or `bfloat16`) is for CUDA and MPS. On CPU the app stays on float32, because half-precision convolutions there are often unsupported or slower. `ALLOW_CPU_HALF=1` keeps the requested dtype anyway.

One model is loaded at a time. Pick another one on the page, or change `MODEL_ID` and restart the process. A ViT-L checkpoint around 1.2 GB needs a machine with room for the weights, the framework, and the activations. On a 4 GB machine that means swap and a quiet desktop. On a GPU machine, `DEVICE=auto` selects CUDA when it is present, and float16 cuts the weight storage. The install path does not change: the same `install_weights.py` call writes the snapshot under `weights/`.

Gated repos need `HF_TOKEN` in the environment or in `config/.env`. Public repos used by the defaults do not.

## Video branches

The originals are grouped into lanes on the Videos page. Fundamentals is the trunk: 001 head and flow, 002 watts vs watt-hours, 003 volts, amps and ohms, 004 the fire triangle, 005 how your body loses heat, 006 heat loss from a room, 008 water and keeping it liquid, and 010 food energy for winter work. Micro-hydro hangs off 001 and holds 007 (why your pipe eats your head), 009 (the intake) and 012 (choosing a turbine, which builds on 009). Batteries and inverters hangs off 003; episode 011 (how a battery stores energy) opens that lane and builds on 010. Fire hangs off 004 and has no episode yet. Water treatment hangs off 008. A card shows the episode number, the duration, whether it is downloaded, and which episode it builds on. A Tree (preview) on the same page (`/videos?view=tree`) is still an older sketch, with placeholder steps that are not these filmed episodes. See [docs/VIDEO_TREE_PREVIEW.md](docs/VIDEO_TREE_PREVIEW.md).

Each branch has a short theme, eight seconds, made from the same synthesised music bed as the episodes (a soft pad and a bell, no samples). The only changes are key, speed, and tone. Sound is off until you turn it on, and then it plays quietly when you open a lane. The settings for each theme are in `config/branch_themes.json`, which is what a future episode render should use. Regenerate the audio with:

```bash
python scripts/render_branch_stingers.py
```

## Tests

```bash
python -m pytest
```

`tests/test_paths.py`, `tests/test_labels.py`, `tests/test_registry.py`, `tests/test_api.py`, `tests/test_models.py`, the `tests/test_firstbook_*.py` files and `tests/test_offline.py` stay offline (`python -m pytest --ignore=tests/test_smoke.py` runs only those). `tests/test_smoke.py` downloads the four tiny presets into `weights/` the first time, runs each one through `POST /api/predict`, and reuses the snapshots after that. The weight tree is gitignored.

## Layout

```text
app.py                      Flask routes
install_weights.py          download or reuse the configured snapshot
paths.py                    portable paths, cache search, hf_hub_download
config/.env.example         model id, revision, task, device
config/models_catalog.json  offline model catalog for the picker
modelwidget/settings.py     environment values
modelwidget/service.py      lazy load and the request lock
modelwidget/capabilities.py RAM, disk, CUDA and backend checks
modelwidget/catalog.py      catalog filtering, install-if-missing, config/.env writes
modelwidget/adapters/       image and text adapters
templates/index.html        upload or text form
static/                     page styles and the fetch client
weights/                    local snapshots, not committed
firstbook/                  The First Book: library paths, maps, videos, video tree preview, remote library, guides, routes
config/maps_catalog.json    known UK map packs, sources and licences
config/videos_catalog.json  Creative Commons videos with credits (yt-dlp fallback)
config/branches.json        branch lanes and which episode each one grows from
config/video_tree_preview.json  placeholder tree for /videos?view=tree
config/branch_themes.json   per-branch music-bed settings for future episodes
config/library_manifest.json  shipped copy of the episodes-v1 manifest
modelwidget/gguf.py         llama.cpp backend for GGUF models (optional)
modelwidget/hosted.py       optional OpenRouter chat for models that will not fit
scripts/                    download_models.py, fetch_demo_map.py, fetch_videos.py, build_video_manifest.py (--remote), render_branch_stingers.py
library/                    offline content: maps/, videos/, guides/
docs/ARCHITECTURE.md        The First Book structure and roadmap
notebooks/winter_book_sandbox.ipynb  Colab/Kaggle notebook: try any model on a free GPU
notebooks/lingbot_map_session.ipynb  Kaggle T4 x2 notebook: 3D map from a walk-through video
notebooks/launch_winter_book.py      starts the app and sets llama.cpp GPU layers
```
