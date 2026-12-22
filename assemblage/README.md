# Assemblage

Pages are generated with all five LoRAs loaded at once on FLUX.2-dev: the
typescript LoRA from `memoir/`, the e-ink tablet LoRA from `notebooks/`,
and the seal, signature, and letterhead LoRAs from `attestation/`. A single
prompt refers to every element, so that one page draws on the typewritten
memoir, the handwritten notebooks, and the marks of attestation together.
The pages are made in [ComfyUI](https://github.com/comfyanonymous/ComfyUI),
from one of its templates with four LoRA loaders added.

All generated pages are kept out of this repository.

Needs a running ComfyUI with FLUX.2-dev, and the five trained LoRAs copied
from each folder's `lora/` into ComfyUI's `models/loras/`.

## Workflow

The starting point is ComfyUI's "FLUX.2 Dev Text to Image" template, with
the 8-bit model files from `Comfy-Org/flux2-dev`:
`flux2_dev_fp8mixed.safetensors`, `mistral_3_small_flux2_fp8.safetensors`,
and `flux2-vae.safetensors`. The template has one LoRA loader, meant for a
Turbo LoRA, and will not run unless that file
(`Flux_2-Turbo-LoRA_comfyui.safetensors`) is present, whether or not it is
used.

Inside the template's node, that loader is given the typescript LoRA, and
four `LoraLoaderModelOnly` nodes are added after it in a chain, for the
notebooks, seals, signatures, and letterheads. The last is connected to the
`on_true` input of the template's model switch. With `enable_turbo_mode`
on, the model passes through all five. The step count that goes with that
mode is changed from 8 to 25; guidance (4.0) and sampler (euler) are left
as the template has them. Pages are 768 by 1024 px, each from a random
seed.

No workflow file is kept here: ComfyUI stores the workflow in the metadata
of every PNG it saves, with the prompt, the seed, and each LoRA's strength.
Dragging a page onto its canvas rebuilds the workflow.

## Settings

| LoRA                   | From           | Save       | Strength |
|------------------------|----------------|------------|----------|
| `typescript-flux2-v1`  | `memoir/`      | step 1,500 | 0.95     |
| `notebooks-flux2-v2`   | `notebooks/`   | step 2,750 | 1.00     |
| `seals-flux2-v1`       | `attestation/` | step 2,000 | 0.60     |
| `signatures-flux2-v1`  | `attestation/` | step 3,000 | 0.40     |
| `letterheads-flux2-v1` | `attestation/` | step 3,000 | 1.00     |

The seals, signatures, and letterheads use their final saves. The
typescript uses an earlier one, because its later saves respond less to the
prompt and give a dense page whatever is asked for.

The prompt joins the caption wording of the two kinds of page, describes
the three marks in the words of their captions, and ends with all five
trigger words:

> a page of a typewritten manuscript, densely filled, and a page of
> handwritten notes, densely filled, together on one sheet, with a printed
> letterhead, a handwritten signature in black ink, and a round embossed
> paper seal in red with a scalloped edge, tpscr, nbk, lthd, sgntr, sglmk

When the prompt departs from the wording of the notebooks' captions, the
handwriting looks less like that of the notebooks.

## Results

The pages were generated on a 96 GB card (an NVIDIA RTX PRO 6000). The
settings above were arrived at through ten sets of test pages, in which the
strength of each LoRA and the wording of the prompt were varied.

Each page is a single sheet on which typewritten lines and handwritten
lines interleave, often on the notebooks' grid. Almost every page has a
seal; many have a signature, and some more than one. A letterhead, or
elements of one, sometimes appears. The writing is not legible, though
short words or parts of words occasionally appear. The balance of
typewritten and handwritten text varies from page to page at the same
settings.

The strengths are uneven for these reasons:

- At equal strengths the typewritten text is more prominent, so the
  notebooks LoRA is given more weight than the typescript.
- The handwriting most closely resembles that of the notebooks when their
  LoRA is at full strength.
- The signatures LoRA draws the handwriting on the page towards that of the
  signatures, so it is kept low.
- The seals LoRA comes through strongly: at 0.60 a seal still appears on
  almost every page.
- The letterheads LoRA does not come through as strongly as the others, so
  it is at full strength.
- With all five at 0.50 the pages lose the look of their sources; with all
  five at 1.00 they seem overdriven, with more distortion of the elements
  overall.
