# The First Book: architecture

The First Book is a fully offline UK survival and know-how library: UK maps,
a practical "tech-hacky" video library (repair, electronics, power, radio,
tools, 3D printing…), short guides, and small local AI models. It grows out
of this model widget template and is built for a 4 GB RAM laptop.

The guiding rule: **after setup, nothing touches the network.** The
exceptions are explicit, user-started actions: a model download
(`POST /api/models/select` or `POST /api/models/<id>/download`), an
explicit Hugging Face search from Discover (`GET /api/models/discover`),
**Download library** on `/videos`, which fetches a remote manifest and
selected video files, and **hosted chat** (`/chat?hosted=1`,
`POST /api/chat/hosted`), which sends a conversation to OpenRouter when
the owner has saved an API key. Search results are cached on disk so a previous
search still shows offline. Map packs can still be copied in by hand or
fetched once by `scripts/fetch_demo_map.py`. `scripts/fetch_videos.py`
(yt-dlp) remains a fallback for the third-party Creative Commons catalog.

## Code layout

```text
app.py                      Flask app: model widget routes + registers the First Book blueprint
paths.py                    project-relative paths, env loading, weight cache search
firstbook/library.py        data root and section folders (LIBRARY_DIR, MAPS_DIR, …)
firstbook/maps.py           map pack listing, MBTiles tile reads (stdlib sqlite3)
firstbook/videos.py         video index from videos.json + sidecars, search, topics
firstbook/remote_library.py remote manifest, Download library, sha256, resume
firstbook/guides.py         Markdown/text guides, keyword search
firstbook/chat.py           First Book chat prompt, history trim and status messages
modelwidget/hosted.py       optional OpenRouter chat for models that will not fit locally
firstbook/web.py            routes for /home, /maps, /videos, /guides, /chat and /api/status
modelwidget/catalog.py      model catalog (category, status), filtering, install-if-missing
modelwidget/discover.py     Hugging Face search (GGUF by default; wider when format/pipeline are set), OpenRouter merge, user catalog, disk cache
modelwidget/classify.py     format, kind, and local / notebook / hosted API routes
modelwidget/capabilities.py RAM, disk, CUDA, backends (incl. optional llama_cpp)
modelwidget/downloads.py    background download jobs, progress, single-file GGUF and ONNX fetch
modelwidget/onnx_audio.py   CPU ONNX audio classifiers (optional onnxruntime); windowing and top-N
modelwidget/gguf.py         llama.cpp wrapper for GGUF models (optional llama-cpp-python)
modelwidget/adapters/llama_cpp.py  text-generation adapter for GGUF
scripts/download_models.py  CLI: list and download catalog models into weights/
scripts/discover_models.py  CLI: search Hugging Face for GGUF models that fit this machine
config/models_catalog.json  curated model catalog
config/models_user.json     user-added discovery picks (gitignored)
config/maps_catalog.json    known UK map packs, sources and licences
config/videos_catalog.json  Creative Commons (CC BY) videos with credits
scripts/fetch_videos.py     fallback YouTube fetch of the catalog videos (yt-dlp)
scripts/build_video_manifest.py  local videos.json, or --remote publishable manifest
scripts/fetch_demo_map.py   setup-time UK map extracts from the Protomaps build
static/js/maps.js           the /maps viewer
static/vendor/              MapLibre GL JS, pmtiles.js, Protomaps style, glyphs, sprites
templates/, static/         bare pages; no CDN, no remote assets
library/                    offline content (see below)
weights/                    model snapshots (unchanged)
```

## Data layout

```text
library/                 LIBRARY_DIR (default: <project>/library)
  maps/                  MAPS_DIR    *.mbtiles, *.pmtiles          (gitignored)
  videos/                VIDEOS_DIR  *.mp4 *.webm *.mkv *.m4v
                                     videos.json, <file>.json      (gitignored)
  guides/                GUIDES_DIR  *.md, *.txt                   (committed)
weights/                 WEIGHTS_DIR Hugging Face cache layout     (gitignored)
```

Point `LIBRARY_DIR` at an external drive to keep big content off the laptop's
internal disk. Each section can be moved on its own. Relative paths resolve
from the project root; set them in `config/.env` or the shell.

## Routes

| Route | What |
| --- | --- |
| `GET /home` | Hub page with counts and machine summary |
| `GET /` | Model widget (unchanged) |
| `GET /api/status` | Content present (map packs, videos, guides, models) and machine capability |
| `GET /maps`, `GET /api/maps` | Map packs on disk + known UK packs |
| `GET /tiles/<pack>/<z>/<x>/<y>[.ext]` | One XYZ tile from `<pack>.mbtiles`; 204 when absent |
| `GET /maps/files/<pack>.pmtiles` | Whole PMTiles file with HTTP Range |
| `GET /videos`, `GET /api/videos?q=&topic=&tag=` | List and search videos; Download library button. `?view=tree` is the placeholder tree (see docs/VIDEO_TREE_PREVIEW.md) |
| `GET /videos/watch/<path>` | Bare player page |
| `GET /videos/file/<path>` | Stream a video already on disk, with HTTP Range (206) |
| `GET /videos/stream/<path>` | Stream a remote episode while online (Range is passed through). Not used once the file is downloaded |
| `GET /api/videos/library`, `POST …/check`, `POST …/download`, `GET …/status` | Remote library manifest, compare, download with progress |
| `GET /guides`, `GET /api/guides?q=` | List and search guides |
| `GET /guides/<slug>`, `GET /api/guides/<slug>` | One guide |
| `GET /chat`, `GET /api/chat/status` | Offline GGUF chat page and readiness |
| `POST /api/chat` | Stream a chat reply (SSE). Body: `{ "messages": [...] }` |
| `POST /api/chat/stop` | Stop the current chat reply |
| `GET /chat?hosted=1` | Same page, using OpenRouter. Optional `hf_id` or `model` |
| `GET /api/chat/hosted/status` | Whether a key is set, and whether a Hugging Face repo is hosted. The key is not returned |
| `POST /api/chat/hosted` | Stream a hosted reply (SSE). Body: `{ "messages": [...], "model": "", "hf_id": "" }` |
| `GET /api/models`, `POST /api/models/select` | Model picker (rows carry `downloadable`, `warnings`, `download`; `planned` listed separately; user picks have `source: user`) |
| `GET /api/models/discover?q=&task=chat` | GGUF chat search when `format` and `pipeline` are omitted. With `format` (`any`, `gguf`, `safetensors`, `onnx`, `mlx`) and `pipeline` (`text-generation`, `image-text-to-text`, `any-to-any`, `audio-text-to-text`, `video-text-to-text`), also lists other Hub repos and merges OpenRouter's public model list. Cached for offline use. The response never includes an API key |
| `POST /api/models/discover/add`, `POST /api/models/discover/remove` | Write or drop a pick in `config/models_user.json` (never the curated catalog) |
| `POST /api/models/<id>/download`, `GET /api/models/<id>/status`, `GET /api/models/downloads` | Background downloads into `weights/` with progress |
| `POST /api/models/<id>/classify-audio` | Score a WAV clip with an ONNX audio classifier (top-N labels). 503 if onnxruntime is missing |

## Maps

* **MBTiles** (SQLite) are read with the standard library. Tiles are stored
  in TMS order, so the route flips `y`. Gzipped vector tiles are sent with
  `Content-Encoding: gzip`; the type comes from the pack's `format` metadata.
* **PMTiles** are served as a file with Range support, so a viewer reads them
  by byte range with no server-side decoding.
* `config/maps_catalog.json` lists UK packs: a Protomaps UK extract
  (PMTiles, via `pmtiles extract … --bbox=-8.65,49.86,1.77,60.86`), a
  self-built OpenStreetMap MBTiles from the Geofabrik UK extract
  (planetiler or tilemaker), and OS Open Zoomstack (Ordnance Survey vector
  MBTiles, about 2.7 GB, Great Britain only, OGL v3).
* **Licences.** OpenStreetMap data is ODbL 1.0 and must be credited
  "© OpenStreetMap contributors"; OpenMapTiles-schema tiles also credit
  "© OpenMapTiles"; OS data credits "Contains OS data © Crown copyright and
  database right". The attribution is shown on the Maps page and must be
  shown by any viewer.

### Adding a map pack

0. Quickest: `python scripts/fetch_demo_map.py` (see below).
1. While online, fetch or build a pack using the `how_to_get` notes in
   `config/maps_catalog.json`. A low `--maxzoom` or small bbox keeps it small.
2. Copy it into `library/maps/` with the catalog `filename`
   (e.g. `uk.pmtiles`). Any other name works too; it just won't pick up the
   catalog's title and licence.
3. Restart nothing: `/api/maps` rescans the folder on every request.

### Demo packs and bigger UK extracts

`scripts/fetch_demo_map.py` is a setup tool: run it once while online. It
fetches the go-pmtiles CLI (v1.31.2) into `tools/` if `pmtiles` is not on
PATH, finds the newest Protomaps daily build, and cuts extracts with HTTP
range requests (the 100+ GB planet file is never downloaded):

| Command | Pack | Size (18 Nov 2026 build) |
| --- | --- | --- |
| `python scripts/fetch_demo_map.py` | `uk-overview.pmtiles` (UK bbox, zoom 0-8) + `bristol.pmtiles` (Bristol and Bath, bbox -2.75,51.38,-2.45,51.56, zoom 0-15) | ~6 MB + ~23 MB |
| `… --uk 12` | `uk-z12.pmtiles`, whole UK to zoom 12 (towns, main roads) | ~350 MB |
| `… --uk 14` | `uk-z14.pmtiles`, whole UK to zoom 14 (streets) | ~1.5 GB |
| `… --only custom --name leeds --bbox=-1.65,53.75,-1.45,53.85` | any city or region, zoom 15 | a few MB to tens of MB |

`--dry-run` prints the size first; `--force` replaces an existing pack. The
viewer overzooms past a pack's max zoom, so a z12 UK pack still works zoomed
in, just with less detail.

### Viewer

`/maps` is a MapLibre GL JS viewer. Everything it loads comes from this
server:

* `static/vendor/maplibre-gl/` MapLibre GL JS 5.24.1 (UMD build, BSD-3-Clause)
* `static/vendor/pmtiles/` pmtiles.js 4.5.0 (BSD-3-Clause), registered as the
  `pmtiles://` protocol and pointed at `/maps/files/<pack>.pmtiles`
* `static/vendor/protomaps-basemaps/` @protomaps/basemaps 5.7.2 style
  generator (code BSD-3-Clause, design CC0), "light" flavour, English labels
* `static/vendor/basemaps-assets/` Noto Sans Regular/Medium/Italic glyphs for
  Latin ranges (0-255, 256-511, 8192-8447; SIL OFL) and the v4 "light"
  sprite (derived from MIT tangrams/icons)

See `static/vendor/README.md` for exact sources and how to update them.

How a pack is drawn (`static/js/maps.js`):

| Pack | Source | Style |
| --- | --- | --- |
| PMTiles, vector, Protomaps schema | `pmtiles://` | Protomaps light basemap with labels |
| MBTiles `pbf`, Protomaps schema | `/tiles/<pack>/{z}/{x}/{y}` | same |
| Vector, other schema (OS Open Zoomstack, OpenMapTiles) | either | plain generic style: every layer as fill / line / point, **no labels** yet |
| PMTiles or MBTiles raster (png/jpg/webp) | either | raster layer |

The map opens on the pack's bounds (catalog `bounds`, MBTiles metadata or the
PMTiles header), falling back to the whole UK. Attribution comes from the
catalog entry, then the pack metadata, then the catalog default
("© OpenStreetMap contributors"), and is shown in the map corner.

Labels outside Latin script (e.g. foreign country names at low zoom) have no
vendored glyphs; MapLibre logs a 404 and draws them with a local system font.
Adding more ranges is just copying more `.pbf` files into the font folders.

## Videos

* Metadata is JSON: `library/videos/videos.json` (see
  `library/videos/videos.example.json`) and optional per-file sidecars
  `<video>.json` that override the manifest entry.
* Fields: `file` (relative path), `title`, `topic`, `tags`, `duration_s`,
  `description`, `source`, `license`, plus `creator`, `creator_url`,
  `license_url` and `attribution` for credited videos. Files without metadata
  still appear.
* Suggested topics (`firstbook.videos.TOPICS`): hydro, batteries,
  starlink-off-grid, repair, electronics, power, radio, computing,
  3d-printing, tools, making, water, food, shelter, first-aid, navigation,
  other. `/videos` groups the list by topic and shows creator and licence;
  the watch page shows the full credit line under the player.
* Streaming uses `send_file(conditional=True)`, so seeking works (Range/206).

### Adding videos

1. Copy files into `library/videos/` (sub-folders allowed).
2. `python scripts/build_video_manifest.py --topic electronics` adds new files
   to `videos.json`, keeps existing notes and fills `duration_s` when
   `ffprobe` is installed.
3. Edit titles and tags in `videos.json`. Record source and licence.

### Creative Commons catalog

`config/videos_catalog.json` holds videos that may be stored offline with
credit: seven CC BY videos (3 hydro, 3 batteries, 1 Starlink off-grid) picked
by Magpie and checked on YouTube on 19 Nov 2026. Entries carry title, URL,
creator, licence, duration, topic, tags and a ready-made attribution line.
`firstbook.videos.load_catalog()` ignores anything that is not CC BY (so no
-NC/-ND/-SA, no standard YouTube licence) and any unsafe file path.

`python scripts/fetch_videos.py` (yt-dlp, ffmpeg recommended) re-checks each
licence on YouTube, downloads H.264/AAC MP4 at 360p or below by default (`--max-height 480` for
sharper copies),
keeps partial streams in the hidden `videos/.downloading/` so the page never
lists them, and rebuilds `videos.json` with the credits. Video files are never
committed. The seven take about 290 MB at 360p (about 500 MB at
480p); H.264 is chosen over AV1/VP9 because it decodes cheaply on old laptops.

### First Book originals

Animated explainers made for The First Book go in `library/videos/originals/`.
They are CC BY 4.0, credited to The First Book / galasfoundry. Episodes 001
to 003 were fact-checked by Murder; episode 004 by Blackbird. The
`<video>.json` sidecar and `.srt` subtitles are committed; the `.mp4` is not.
Episodes 001 to 012 (about 5 to 9 MB each at 720p) are on the `episodes-v1`
release. `/videos` lists them in branch lanes: fundamentals holds 001 to 006,
008 and 010; micro-hydro (007, 009, 012) hangs off 001; batteries (011) hangs
off 003 and builds on 010; fire still hangs off 004; water treatment hangs off 008. If the file is not on disk and the machine is online, the watch page plays it
through `/videos/stream/...`, which reads the release (including Range
requests) and sends the bytes to the player. Download library, or the button
on the card, saves a copy, and that copy is what plays with no network. The watch page shows the credit line (without
the "reduced resolution" note used for the YouTube copies) and serves the
`.srt` as WebVTT on `/videos/subtitles/...` for a `<track>` element.

`config/branches.json` is the lane map. `config/branch_themes.json` is the
per-branch variation of the synthesised music bed. Short ogg and mp3 stingers
live in `static/audio/branches/` and play quietly when a lane is opened, after
the sound control is turned on. `scripts/render_branch_stingers.py` regenerates
them.

### Remote video library

The primary way to add videos, once a host is configured, is the
**Download library** button on `/videos`. It fetches a versioned
`firstbook.library.v1` manifest from `FIRSTBOOK_LIBRARY_URL` (or a local
file / URL in `FIRSTBOOK_LIBRARY_MANIFEST`), shows what is new or
updated, and streams selected files to `.part` files, verifies sha256,
and renames them into `library/videos/` atomically. Interrupted downloads
resume. Already-present files keep playing with no network. If the
manifest cannot be reached, the page keeps working from disk and shows
when the manifest was last checked.

The default URL is the live GitHub Release `episodes-v1`
(`https://github.com/galasfoundry/ModelWidgetTemplate/releases/download/episodes-v1/`).
Publishing a new episode is: render the files, run
`python scripts/build_video_manifest.py --remote --base-url URL -o manifest.json`,
upload the files and the manifest. No app code change, and no videos in
git. Hosting options (GitHub Releases, the Internet Archive, later a
self-hosted server) are in `docs/REMOTE_VIDEO_LIBRARY.md`. A URL that
still contains `library-placeholder` is treated as not live.

## Guides

Plain `.md`/`.txt` files in `library/guides/`. The first line or heading is
the title; search ranks by keyword counts (title hits weigh more). Pages show
raw text for now. The two shipped guides are **placeholders** that only
explain the format; real guides should cite where their content came from.

## Models

The picker is extended, not replaced:

* Every catalog entry has `category` (`vision`, `text`, `llm`, `audio`,
  `other`; inferred from `task` when missing) and `status`:
  * `available`: download and use from the picker;
  * `downloadable`: download any time; use only when its backend is
    installed (the GGUF chat models need `llama-cpp-python`);
  * `planned`: listed under `planned` only; download (409) and select (404)
    refuse it.
* **Downloads are separate from activation.** `modelwidget/downloads.py` has
  a `DownloadManager` (one background worker thread, one job per model, state
  in memory) behind `POST /api/models/<id>/download`, `GET
  /api/models/<id>/status` and `GET /api/models/downloads`, and the same
  `download_entry()` powers `scripts/download_models.py`. Files land in
  `weights/` through `hf_hub_download(cache_dir=weights/)`. Progress comes from
  huggingface_hub's own progress bars, capped at the planned size. Errors are
  turned into readable messages (offline flag, network/proxy, gated, 404,
  disk) and kept on the job.
* RAM and disk limits block downloads as well as use. A missing backend only
  blocks use. LLM entries of 700 MB or more on a machine with 4.5 GB RAM or
  less carry a warning.
* Four small GGUF chat models, each pinned to a verified Hugging Face commit
  and **one** quantised file: Gemma 3 270M (Q4_K_M, ~253 MB), SmolLM2 360M
  (Q8_0, ~386 MB), Qwen2.5 0.5B (Q4_K_M, ~491 MB), Llama 3.2 1B (Q4_K_M,
  ~808 MB). Gemma and Llama have their own licence terms (noted per entry).
  With `llama-cpp-python` installed, `modelwidget/adapters/llama_cpp.py`
  loads the file through `modelwidget/gguf.py`, `MODEL_FILE` names it in
  `config/.env`, and `ModelService` fetches only that file if it is missing
  (`paths.ensure_file`).
* Every catalog entry has `format` (`gguf`, `onnx`, or `hf` for a normal
  Hugging Face snapshot) and `kind` (`chat` for the GGUF models, otherwise
  the task, such as `audio-classification`). Older entries with no `format`
  still load: a `gguf_file` means `gguf`, and the chat task stays
  `text-generation` so existing GGUF download and chat behaviour is unchanged.
* **Nocmig for WildSonic** is the first ONNX model
  (`MetiShivaraj/nocmig-wildsonic-ai`, file `nocmig_fp32.onnx`, about 25 MB,
  SHA-256 pinned in the catalog). It is an audio classifier: mono input
  `audio` of 72,000 samples (3 seconds at 24 kHz), output `scores` over 431
  labels. The spectrogram is inside the graph, so the card feeds a raw
  waveform (`preprocessing`: `raw-waveform`). The pack's `model.json` sets
  `scoreActivation` to `none` and quotes confidence thresholds of 0.3 and
  0.5, so the scores are already probabilities and the card does **not**
  apply a sigmoid. A future model is another catalog entry. Fields a new
  ONNX row can set: `onnx_file`, `labels_file`, `sha256`, `input_sample_rate`,
  `input_length`, `preprocessing` (`raw-waveform`, or `cqt` for a model such
  as lv-chordia that this card will list but not run), and `license`.
  The card shows the catalogue licence text. Nocmig is CC BY-NC-SA 4.0
  (non-commercial, share-alike), an unofficial conversion of Chirpity, not
  endorsed by the original author. It runs on CPU (`onnxruntime`); the app
  still starts if that package is missing, and the card says how to install
  it. `POST /api/models/<id>/classify-audio` accepts a WAV, resamples to the
  catalog rate, splits into fixed windows (the last is padded), and returns
  the top labels by the maximum score across windows, with the time of that
  peak. It does not replace the picture or chat model.
* `/chat` is a bare streaming chat page for those GGUF models. It sends
  `POST /api/chat` (SSE) with the session history, a short First Book system
  prompt, and `CHAT_MAX_TOKENS` (default 384). The model's GGUF chat template
  is applied. History is trimmed to fit `LLAMA_N_CTX` (default 2048). Stop
  (`POST /api/chat/stop`) and Clear are on the page. `/api/predict` is
  unchanged and still uses `MAX_NEW_TOKENS` (40). If llama-cpp-python is
  missing or no chat model is downloaded and selected, the page shows a
  short message, the install command from `requirements-optional.txt`, and a
  link to the model page, and does not crash.
* See the README section "Downloading models" for the CLI and
  troubleshooting (MODEL_WEIGHTS, HF_HUB_OFFLINE, disk space, proxies).
* **Discover routes.** A GGUF file at or under 1000 MB is `local`. safetensors or ONNX at or under 4 billion parameters (or, with no parameter count, a repo at or under 8192 MB) is `notebook`, with a snippet whose model id is already filled in. Anything bigger, MLX, or no open weights is `hosted` (shown as hosted API). OpenRouter's public model list is merged in on that wider search. `format` is `API-only` when the listing has no open weights. An id ending in `:free` is badged free. Sizes come only from `safetensors.total`, a chosen GGUF file, or `usedStorage`.
* **Hosted chat** is separate from the local GGUF path. On the Models page,
  **Open hosted chat** (and **Try hosted** on a Discover row marked
  "won't fit", including repos of 11B or more listed as too big to download)
  opens `/chat?hosted=1`. The server calls OpenRouter's chat completions
  API with a key from `OPENROUTER_API_KEY` or `config/hosted.local.json`
  (gitignored). The default model is `openrouter/free`. A Hugging Face GGUF
  repo is matched to a hosted id when OpenRouter publishes one; otherwise
  the page says that repo is not hosted. No local weights are loaded for
  that request. Free-tier limits are in the README.

## Roadmap

1. Fix the UI bugs Robin found in the model picker page (see Known issues).
2. Map viewer follow-ups: labels and a proper style for OS Open Zoomstack /
   OpenMapTiles packs, search by place name, GPS position, offline routing.
3. Chat-style page for the GGUF models: done (`/chat`, streaming, history, system prompt).
4. Render Markdown guides (small vendored or stdlib renderer); real guides
   with cited sources.
5. Video thumbnails (ffmpeg optional) and a nicer browse-by-topic page.
6. Optional: full-text search index (SQLite FTS5) across guides and video notes.
7. Packaging for a 4 GB laptop: one start script, content on external drive.

## Known issues

* **UI bugs in the model picker page** (from the merged PR #2) were seen by
  Robin in the browser and are **not fixed yet**; this structure work leaves
  that page as it was apart from the shared navigation bar. The picker now
  has bare Download / Use buttons and a progress line per model.
* Download jobs live in memory: restarting the app forgets their history
  (files on disk are still detected). There is no cancel button yet; stop the
  app to stop a download. With huggingface_hub 2.x an interrupted file
  restarts from zero (Xet transfers do not resume); partial leftovers are
  cleaned on the next attempt.
* The new section pages are deliberately bare (plain lists, raw-text guides).
* The map viewer is bare: one pack at a time, no place search, and the
  generic style for non-Protomaps vector packs has no labels.
* `scripts/build_video_manifest.py` drops entries whose files are gone.
* YouTube rate-limits downloads from some networks ("HTTP 403", "confirm
  you're not a bot"). `scripts/fetch_videos.py` waits and retries; otherwise
  run it again later and it resumes. It does not use browser cookies.
