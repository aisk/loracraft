---
name: loracraft
description: Train SDXL or Anima LoRAs with LoraCraft on this machine - build the dataset, caption it, train, judge the preview images and export the best round. Can also draw the dataset with another model, to carry its style over. Use when asked to train, make or fine-tune a LoRA, to generate a training set, or to check, stop or export a LoraCraft training.
---

# Training a LoRA with LoraCraft

LoraCraft is a local LoRA workbench with an HTTP API on `http://127.0.0.1:8600/api`, the same one its web page uses: whatever you do shows up there for the user, and theirs for you. Its data model is **project** (one LoRA: name, `kind` = `character` | `style` | `concept`, `trigger` word) → **images** with their captions → **runs** (trainings, queued and run one at a time on the GPU) → **checkpoints** (one LoRA file per round) and **samples** (preview images per round).

Talk to it with `lc.py` in this skill's folder, with any Python 3.10+: `python <this skill's folder>/lc.py <command>`.
- `lc.py api METHOD PATH [-q KEY=VALUE ...] [--body JSON | --body-file FILE]`: one request, PATH after `/api/` (`api GET projects/3/images`); `-q` adds a query parameter, encoded (paths with spaces or `\` included). From PowerShell, write the body to a UTF-8 file and pass `--body-file`: JSON on its command line loses its quotes. In JSON a Windows path is written with `\\` or `/`.
- `lc.py schema [NAME]`: a request type from the API schema, with every field, its default and its limits (`schema RunSettingsIn` for training settings, `schema TaggingProfile`); without NAME, the list.
- `lc.py up`, `lc.py wait-tagging PROJECT_ID`, `lc.py wait-run RUN_ID`, `lc.py wait-generation BATCH_ID`: below.

Exit 1 means refused or failed, with the reason on stderr (`422` lists the fields at fault).

## Steps

1. **Connect**: `lc.py up`. Done when it prints the URL. It starts LoraCraft in the background when nothing answers; if the `loracraft` command is missing, ask the user how they run it.
2. **Project**: `api GET projects` and reuse the one the user means, or create one: `api POST projects --body '{"name": "Mika", "kind": "character", "trigger": "mika"}'`. The kind steers captioning and the training defaults; the trigger is a rare word the LoRA binds to (an existing project's, if it has one, keeps being used). Done when you have the project's `id`.
3. **Dataset**: `api POST projects/{id}/images/import --body '{"path": "D:/data/mika"}'` copies a folder's images in, and a `.txt` beside an image with the same name becomes its caption. Duplicates are skipped. Done when `api GET projects/{id}/images` lists them. Tell the user when the count is outside what usually works (character 15–50, style 30–150, concept 20–60) or many images are under 768 px on the short side, and let them decide.
4. **Captions**, when images have none or the user asks for new ones:
   1. `api GET settings` → `tagger_backend`: `local` (a WD tagger, Danbooru tags, no setup) or `llm` (a vision LLM, set up by the user in the web page's settings).
   2. `api POST projects/{id}/tagging/run --body-file job.json` with `{"image_ids": [...], "profile": {"goal": "character"}}`; the profile follows `schema TaggingProfile` (`fixed_traits` for a character, `concept` for a concept). Then `lc.py wait-tagging {id}`; the first local run downloads the tagger.
   3. Results are suggestions, not captions yet: read them in `api GET projects/{id}/tagging` → `suggestions` [{`image_id`, `caption`, `issues`}], then `api POST tagging/accept --body '{"image_ids": [...]}'` (optionally `"captions": {"<image id>": "edited caption"}`) or `tagging/discard`. Replace captions the user wrote only when they asked to.
   4. Every caption should start with the trigger: `api POST tags/edit --body '{"image_ids": [...], "add": ["mika"], "add_position": "start"}'`. Done when every image has a caption with the trigger.
5. **Settings**: `api GET projects/{id}/runs/draft`. It answers `config` (complete settings: the last run's, or what suits this project and dataset), `total_steps` and `problems`. Add `-q base_model=<path>` to pick a model from `api GET models` (it then sets that family's own settings and, for Anima, its text encoder and VAE), and `-q fresh=true` to ignore the last run. Change only what the user asked for, by the field names of `schema RunSettingsIn`. Leave `gradient_checkpointing` on, also to train faster: the trainer turns it off by itself for as much of the model as fits the GPU. Done when `problems` is empty, or what remains is something the user accepted. A missing model folder goes in with `api PATCH settings --body '{"model_dirs": ["D:/ComfyUI/models/checkpoints"]}'`.
6. **Train**: `api POST projects/{id}/runs --body-file run.json` with `{"name": "first try", "config": <the config>}`. It is queued and starts when the GPU is free. Then `lc.py wait-run {run id}` (one progress line per phase or round on stderr, the finished run on stdout); a run takes from tens of minutes to hours, so give the command a long timeout or run it in the background, and pass `--timeout SECONDS` to come back and wait again. A run of 100 steps or more may first spend a minute or so in the phase `tuning`, fitting itself to the GPU, with the step still at 0. Done when it exits: `done` is 0; `failed` or `stopped` is 1, with `progress.error`.
7. **Judge**: the run's `directory` holds `samples/e<round>_p<prompt>.png` (round 0 is before training, to compare against) and `checkpoints/<name>.safetensors`, listed in `samples` and `checkpoints`. Look at the previews: the best round shows the subject faithfully while the prompt still changes pose, clothing and background; late rounds that copy the training images or blur into one look are overtrained. Record your pick: `api PATCH runs/{run id} --body '{"best_checkpoint": "<checkpoint file name>", "notes": "why"}'`.
8. **Export**: `api POST runs/{run id}/export --body '{"checkpoint": "<file name>"}'` copies it to the export folder under a readable name and answers its `path`. Another LoRA of that name is never replaced: the new one then gets `_2`, `_3`… at the end, so go by the `path`. Needs `export_dir` in settings (for example ComfyUI's `models/loras`); ask the user for it when it is empty. Report the path, the round and why it won.

## Drawing the dataset with another model

Instead of (or besides) importing in step 3, when the user wants a look that some model on this machine already draws. Captions come with the images, so step 4 is not needed. The request follows `schema GenerationIn`.

1. `api GET projects/{id}/generations/draft` (`-q base_model=<path>` for a model from `api GET models`) answers a complete `request` and `problems`. Set in it:
   - `source.loras`: `[{"path", "weight"}]` to draw with LoRAs on top of the model; `api GET models` lists them under `loras` with their `architecture` (must be the model's) and most common training `tags`, the trigger word among them. A style's trigger goes into `styles`, a character's into `fixed_tags`.
   - `styles`: one string with the look, as a prompt (artist, medium and quality tags; `(tag:1.2)` weights and `\\(` for a literal parenthesis work). It is never captioned, so no content belongs in it.
   - Content: `count` images made up by `preset` (`varied`, or `character` for one person) in a `direction` (`any`, `everyday`, `fantasy`, `scifi`, `nature`), and/or `own_prompts` (each drawn `images_per_prompt` times).
   - `fixed_tags`: in every image; a character's permanent traits with `1girl` or `1boy`, or the concept. Written as plain tags, without escapes.
2. `api POST projects/{id}/generations/preview --body-file request.json` shows prompts and captions without drawing. `warnings`: `subject_in_style`, `single_character` (a style learned from one character), `not_described` (no `fixed_tags` for a character or concept), `subject_not_counted` (neither `1girl` nor `1boy`), `no_trigger`. `<lora:…>` and `BREAK` in prompts are ignored.
3. Unsure about the look: the same request with `"purpose": "trial"`, several `styles` and a small `count` draws the same contents in each. Compare, and choose with the user.
4. `api POST projects/{id}/generations --body-file request.json`, then `lc.py wait-generation {batch id}`. The images are `<directory>/images/<index>.png`. A batch can be `done` with a few images failed: when `num_drawn` is below `num_images`, `api POST generations/{batch id}/resume` draws the missing ones. Ask for about twice as many as the dataset needs.
5. Look at them. `api POST projects/{id}/generations/decide --body '{"image_ids": [...], "decision": "kept"}'` (or `"discarded"`, `""`), with the `id`s from `api GET projects/{id}/generations/images`; discard broken anatomy, text, and whatever does not match its `caption`. `generations/redraw` with `{"image_ids": [...]}` draws some again with other seeds: it marks the originals as discarded and answers a list of new batches, each to `wait-generation` for and look at in turn.
6. `api POST projects/{id}/generations/add` copies the kept images into the dataset with their captions. Go on with step 5 of training.

`api POST generations/{batch id}/stop` ends a batch after the current image; `resume` draws what is missing.

## Other operations

- `api GET runs/{id}`: status (`queued`, `running`, `done`, `stopped`, `failed`) and `progress` (`phase`, `step`, `total_steps`, `epoch`, `loss_avg`, `seconds_per_step`, `error`). `api GET runs/{id}/events -q offset=N`: the raw event log from byte N, with `next` for the following call.
- `api POST runs/{id}/stop`: ends a run after the current step, keeping the rounds saved so far. `api POST runs/{id}/resume`: carries on a stopped or failed run when it is `resumable`.
- `api GET trainer`: whether this machine can train (`ready`, `problem`, `device`).
- Deleting (`DELETE runs/{id}`, `DELETE generations/{id}`, `DELETE projects/{id}`, `POST images/delete`) removes files for good: ask the user first.
