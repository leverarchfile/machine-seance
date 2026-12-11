# Notebooks

A training set is built from two collections of notebooks: handwritten A5
notebooks, scanned with a document camera using the two shell scripts
below, and digital notebooks written on an e-ink tablet (a Supernote
Manta). `notebooks.py` prepares the training set, cropping and evening out
the scans, resizing every page, and giving each a caption. A LoRA on
FLUX.2-dev is trained on the set with
[AI Toolkit](https://github.com/ostris/ai-toolkit). With that LoRA loaded
in ComfyUI, `notebooks.py` generates new pages. Every stage is resumable
per page.

Everything that holds the notebooks' content is kept out of this
repository: the scans, the tablet pages, the manifest describing the
notebooks, the training set, and the trained weights.

Needs `notebooks.csv` beside the script (copy `notebooks.example.csv` and add
one row per notebook), `v4l-utils` and `ffmpeg` for scanning, and a running
ComfyUI for generation. Run with `uv run notebooks.py <stage>`. `--help`
lists the stages.

## Scanning

The document camera (IPEVO V4K) is left in place over the open notebook. A
USB foot pedal, which sends a keypress, takes each frame so both hands are
free for turning pages (any key on the keyboard works instead).

`lock-camera.sh` turns off the camera's automatic focus, exposure, and white
balance and pins each to a fixed value, so every frame is taken under the
same settings. It is run at the start of each session, since the camera
forgets them when unplugged.

`capture.sh <notebook-id>` saves one full-resolution frame per pedal press as
`scans/nbNNN/nbNNN_pPPP.png`, resuming from the last saved page.

## Stages

| Stage      | Input → output                                                  |
|------------|-----------------------------------------------------------------|
| `process`  | `scans/` → `processed/` (cropped, lighting evened out)          |
| `sheet`    | `processed/` → `out/sheets/` (one contact sheet per notebook)   |
| `export`   | `processed/` + `digital/` → `datasets/` (1024 px, captioned)    |
| `caption`  | one dataset → another (same pages, each described)              |
| `generate` | prompt → a new page, through ComfyUI                            |
| `status`   | page counts per notebook and stage                              |

A stage skips pages whose output exists; `--notebook nb003` restricts it to
one notebook, and `--force` redoes pages. `process --preview FRAME` draws
the crop box on one scanned frame, for setting the crop. Sharpness is
logged per page to `out/process_log.csv`, and pages below a threshold are
marked on the contact sheet. Tablet pages skip `process`: they are rendered
from the tablet's PDF exports with `pdftoppm` into `digital/` and picked up
by `export`.

## E-ink tablet notebooks

There are 38 notebooks from the e-ink tablet, 545 pages in all. The pages
are handwritten notes in black on a 5mm grid template, with typed headings
in black boxes, lists, arrows, and diagrams. `caption` describes 401 of
them as densely filled, 123 as partly filled, and 13 as a few lines; 8 are
blank.

A LoRA on FLUX.2-dev was trained on this set with `flux2-lora.yaml`, on a
96 GB card (an NVIDIA RTX PRO 6000): 3,000 steps at 768 and 1024, at about
3.5 seconds per step. A save every 250 steps was kept, with samples from
three caption-worded prompts and the trigger word alone.

The samples follow their captions: a page asked for as densely filled, or
as a few lines, comes out so, and a typed heading in a black box appears
when it is named. The writing does not form words. Because each caption
describes the page, the trigger word alone produces unrelated images;
prompts use the caption's wording with the trigger word at the end.

## Manifest and captions

`notebooks.csv` has one row per notebook: `id`, `type` (`lined`, `grid`, or
`digital`), and free-text `notes`. At export, each page gets a caption file
with the sentence for its type, set in `CAPTIONS` at the top of the script
and ending in the trigger word `nbk`.

`caption --source A --name B` makes a described copy of a dataset: the
same images in `datasets/B/`, each with a sentence about its own layout
(how full the page is; headings, lists, columns, arrows, diagrams) in
place of the sentence for its type, again ending in `nbk`. How full the
page is is measured from the image. What is drawn on it is listed by a
local vision model (Qwen3.8-27B) through Ollama, which is told not to read
the writing. Ollama is expected on the same machine; set the `OLLAMA_HOST`
environment variable to use one elsewhere. `--limit 10` does ten pages
spread across the set, for checking the sentences before the rest. They
are also logged to `out/caption_log.csv`.

## Settings

Everything that depends on the camera, the rig, or the paper is a constant
at the top of the script: crop, rotation, lighting correction, the blur
threshold, export size, captions, the fullness measure, the Ollama address,
model, and captioning instruction, and the ComfyUI address and workflow
node ids.

## Training and generation

Training uses AI Toolkit with `flux2-lora.yaml`, from a `datasets/` export
copied to the training machine; the config names the dataset folder and
the training settings. It follows AI Toolkit's standard FLUX.2 settings,
with the model and its text encoder loaded at 8-bit. Both are placed on
the GPU at start-up, and the text encoder is unloaded once the captions
are cached; training then uses about 38 GB. FLUX.2-dev is gated on Hugging
Face, so its licence must be accepted and `HF_TOKEN` set. `flux-lora.yaml`
is the same job on FLUX.1-dev, kept as a fallback; a LoRA only loads on
the model it was trained on.

With AI Toolkit at commit `e811eda` (1 December 2026) and PyTorch 2.13,
three changes are needed on the training machine:

- `opencv-python` replaced by `opencv-python-headless` at the same
  version, because the server has no display libraries.
- Caption caching set to one caption at a time (`size = 1` in
  `flush_pending`, `toolkit/dataloader_mixins.py`). The default batch ran
  out of GPU memory with FLUX.2-dev's text encoder.
- The device check in `get_prompt_embeds`
  (`extensions_built_in/diffusion_models/flux2/flux2_model.py`) changed to
  compare device types. As written, it moved the 8-bit text encoder to the
  GPU again for every caption, and the second move failed. `low_vram: true`
  failed with the same error.

The trained file goes into ComfyUI's `models/loras/`. `generate` sends a
workflow exported from ComfyUI in API format to the running ComfyUI, with
the prompt and a random seed filled in, and saves the result.
