# LoraCraft

A LoRA training workbench: manage datasets, captions, training runs and results in one place.
For SDXL and Anima.

## What it does

- **Dataset**: import images with their captions, browse and filter by tag, edit tags one image at a
  time or in bulk, spot missing captions and undersized images.
- **Generated datasets**: have a model that already draws the look you want make the images, pick
  the good ones, and train another model on them. Captions come from the prompts.
- **Auto-captioning**: captions are written according to what the LoRA is for: a character, a style
  or a concept. Either by a tagger model on this machine (a WD tagger: no setup, no GPU, Danbooru
  tags only) or by a vision LLM (any OpenAI-compatible endpoint, local or hosted), which follows
  instructions and can also write sentences. Results are suggestions you accept or discard; with a
  tag dictionary installed, tags invented by an LLM are flagged or corrected.
- **Training**: a self-contained LoRA trainer for SDXL and Anima, with plain-language setup, a
  queue, live progress and preview images after every round. LoRAs are saved in kohya's format,
  which ComfyUI loads for both.
- **Results**: preview images of every round side by side, pick the best round, export it.

## Layout

```
src/loracraft/
  server/        FastAPI backend: projects, dataset, auto-captioning, image generation, GPU queue
  trainer/       SDXL and Anima LoRA trainer, runs as its own process
  generator/     draws images with a base model, runs as its own process
  vendor/kohya/  code adapted from kohya-ss/sd-scripts (Apache-2.0)
web/             Svelte frontend
skills/          an Agent Skill for training from an AI agent
tests/
```

## Install

Requires Python 3.12. Training needs a GPU that PyTorch drives through CUDA or ROCm; the dataset
and captioning tools work without one.

Apple Silicon (MPS) is wired up but **has never been run on a Mac**: expect it to need fixes. It
trains in full precision only, so it wants a lot of memory. On a Mac, plain `pip install loracraft`
is enough, since the PyTorch build on PyPI includes MPS.

Install PyTorch **first**, from the index that matches your GPU, then LoraCraft. Which index that is
(CUDA version, ROCm, …) is listed at [pytorch.org](https://pytorch.org/get-started/locally/):

```sh
python -m venv .venv                 # then activate it
pip install torch --index-url <index for your GPU>
pip install loracraft
```

The order matters. LoraCraft accepts any PyTorch build, so the one you installed is kept; without
one, `pip install loracraft` brings the default build from PyPI, which on Windows cannot use the
GPU. If that happened, repeat the `pip install torch …` line with `--force-reinstall`. The training
page tells you when the installed PyTorch cannot train.

## Run

```sh
loracraft                            # http://127.0.0.1:8600
python -m loracraft --port 8700      # the same, on another port
```

To use it as an app in a window of its own rather than in a browser tab, install the `app` extra:

```sh
pip install "loracraft[app]"
loracraft --window
```

The window uses the system's web view: WebView2 on Windows (part of Windows 11), WKWebView on
macOS; on Linux it needs GTK or Qt WebKit from the system packages, see the
[pywebview documentation](https://pywebview.flowrl.com/guide/installation.html). Closing the window
does not stop a training run in progress: it carries on, and LoraCraft picks it up when started
again.

## Models

Point LoraCraft at the folder that holds your models (ComfyUI's `models` folder, or one of its
subfolders such as `models/checkpoints`: the other ComfyUI folders next to it are then searched as
well).

- **SDXL**: a single-file checkpoint (`.safetensors`), v-prediction models included.
- **Anima**: three files, as ComfyUI uses them: the model (`diffusion_models/anima-….safetensors`),
  the Qwen3-0.6B text encoder (`text_encoders/qwen_3_06b_base.safetensors`) and the Qwen-Image VAE
  (`vae/qwen_image_vae.safetensors`), all from
  [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima). The first Anima training
  also downloads the two tokenizers it needs (a few MB, no weights) from Hugging Face: Qwen3's
  and T5's. An Anima step at 1024×1024 takes about 2.5 times as long as an SDXL step.

User data (database, images, runs) lives in the per-user data directory, printed at startup:
`%LOCALAPPDATA%\loracraft` on Windows, `~/Library/Application Support/loracraft` on macOS,
`~/.local/share/loracraft` on Linux. Set `LORACRAFT_HOME` to keep it elsewhere.

## Speed and memory

Before a training starts, a few steps are tried to find how much of the model fits the GPU without
gradient checkpointing, which saves memory but computes most things twice. This takes a minute or so
and changes only how long the training takes, not what is learned. Closing other programs that use
the GPU gives it more room.

On cards without a fused attention kernel in PyTorch, such as AMD's RX 6000 series, attention is
computed in slices, which needs far less memory. Previews are decoded in tiles for the same reason.

## Generating a dataset with another model

To carry a look from one model over to another, for example from an SDXL checkpoint to Anima, a
project's images can be drawn by the model that has the look:

1. **The look**: choose the model and write the style as a prompt (artist and medium tags, quality
   tags). Several styles can be tried on the same few contents and seeds. Where the model needs help,
   add LoRAs for a style or a character on top of it.
2. **The content**: written by you, one prompt per line, or made up from a preset: *varied* (other
   people and places in every image, some with nobody in them) or *character* (you give the
   permanent traits, everything else varies), in an everyday, fantasy, science fiction or nature
   setting. Presets combine common Danbooru tags, use them equally often and avoid contradictions.
3. **The choice**: keep the good ones, have others drawn again, and add what you kept to the dataset.

The style never enters the captions, and neither do the fixed traits of a character or concept, so
that they bind to the trigger word. A style LoRA wants many characters and scenes: with only one, it
learns that character too.

Prompts take the WebUI's weight syntax: `(x)`, `(x:1.2)`, `[x]`, and `\(` `\)` for real parentheses.
For Anima the weights are removed, since it does not know them. `<lora:…>` in prompts is ignored:
LoRAs are chosen beside the model, from ComfyUI's `loras` folder or any other model folder. They have
to be plain LoRAs for the same architecture, not LoKr, LoHa or DoRA.
Images are drawn when the GPU is free, in turn with trainings, and a batch that was stopped can be
continued. Check the licences of the model and LoRAs you draw with: some restrict
training on their images.

## Training from an AI agent

An agent that can run commands, such as Claude Code, can do everything the training page does
through LoraCraft's API: import and caption a dataset, start a training, look at the previews and
export the best round. [`skills/loracraft`](skills/loracraft) is an
[Agent Skill](https://agentskills.io) that tells it how; copy that folder into the agent's skills
folder (`~/.claude/skills/` for Claude Code). It talks to LoraCraft through `lc.py`, which needs
only Python, and starts LoraCraft when it is not running.

The API answers on this machine only. Its full description is at
`http://127.0.0.1:8600/openapi.json`; `GET /api/projects/{id}/runs/draft` gives the settings a new
training starts from, the same as the training page opens on.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Node.js.

```sh
uv sync                              # Python environment, including PyTorch
cd web && npm install && npm run build
uv run loracraft
```

`uv sync` installs the `torch-rocm` dependency group, which pins PyTorch to the AMD ROCm build for
Windows and RDNA2 cards (`device-gfx1030`). For another AMD card, change the `device-gfx…` names;
for another vendor, replace the group.

`npm run build` writes the web UI into `src/loracraft/web_dist/`, from where the server serves it.
For frontend work, run `npm run dev` in `web/` alongside the server and open http://localhost:5600.

To build the distributions (the web UI must be built first):

```sh
uv build
```

To release, set the new version in `pyproject.toml`, commit, then tag that commit and push the tag.
The release workflow builds the distributions, uploads them to PyPI and creates the GitHub release:

```sh
uv version 0.2.0                     # also updates uv.lock
git commit -am "🔖 Release 0.2.0"
git tag v0.2.0 && git push origin main v0.2.0
```

## Training worker

A run is a directory containing `config.json` (see `trainer/config.py`):

```sh
python -m loracraft.trainer <run_dir>
```

It writes `events.jsonl`, `checkpoints/` and `samples/` into the same directory. Create a file
named `stop` there to stop gracefully. Checkpoints use kohya's key names and metadata, so they load
in ComfyUI and WebUI.

Until a run has finished, the directory also holds `state.pt`: the weights, optimizer and position
as of the last completed epoch, or of the step at which the run was stopped. Remove `stop` and start
the worker on the directory again to carry on from there.

## Generation worker

A batch of images is a directory containing `config.json` (see `generator/config.py`), with every
image spelled out: prompt, size and seed.

```sh
python -m loracraft.generator <batch_dir>
```

It writes `images/<index>.png` and `events.jsonl` there. Create a file named `stop` to end it after
the current image. Started again (without `stop`), it draws the images that are missing.

## Local tagger

The tagger on this machine is a [WD tagger](https://huggingface.co/SmilingWolf) run with ONNX
Runtime. The model (0.4 to 1.3 GB) is downloaded into the Hugging Face cache on first use. It runs
on the CPU, at a few seconds per image for the largest model; if the installed ONNX Runtime build
has a CUDA or DirectML provider (`onnxruntime-gpu`, `onnxruntime-directml`), that is used instead.

## Tag dictionary

To validate Danbooru tags written by a vision LLM, put a tag list such as `danbooru.csv` (first
column: tag name) into `<workspace>/dictionaries/`. Without one, validation is skipped. The local
tagger only writes real tags and is not checked.

## Tests

```sh
uv run pytest
```

## Third-party code

`src/loracraft/vendor/kohya/` contains modified code from
[kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts), licensed under Apache-2.0. See the
README in that directory for the source commit and the list of changes.
