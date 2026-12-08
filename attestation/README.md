# Attestation

Three training sets are built from marks of attestation found on Wikimedia
Commons: embossed paper seals, signatures, and letterheads cut from scanned
letters. `attestation.py` downloads the freely usable images in a Wikimedia
Commons category, recording where each came from and under what licence. A
local vision model, through Ollama, sets aside images that are not the kind
of mark wanted and finds where the printed letterhead ends on each letter,
so that it can be cut out. Each set is then exported on an opaque ground,
within a range of sizes, with a caption naming its colours and a trigger
word. A LoRA on FLUX.2-dev is trained on each set with
[AI Toolkit](https://github.com/ostris/ai-toolkit). Downloading, filtering,
and cropping are resumable per image.

Everything downloaded from Wikimedia Commons, or derived from it, is kept
out of this repository: `commons/`, which holds the images and their
manifests, and `datasets/`, `lora/`, and `out/`. The manifests record each
file's source page, licence, and author.

Needs Ollama with the vision model below for `filter` and `crop`. Run with
`uv run attestation.py <stage>`. `--help` lists the stages, with the
commands used for the three sets as examples.

## Stages

| Stage      | Input → output                                                 |
|------------|----------------------------------------------------------------|
| `tree`     | category → its subcategories, with their file counts           |
| `list`     | category → file counts by licence and size; nothing downloaded |
| `download` | category → `commons/NAME/` (images and manifest)               |
| `filter`   | `commons/NAME/` → failures moved to `commons/NAME/rejected/`   |
| `crop`     | `commons/NAME/` → `commons/NAME/cropped/` (letterhead strips)  |
| `sheet`    | a folder under `commons/` → `out/sheets/NAME_NN.png`           |
| `export`   | a collected set → `datasets/KIND/` (images and captions)       |

`list` and `download` take `--depth N` to include N levels of subcategory
(default 0, the category's own files). `download --name` sets the folder,
which is otherwise named after the category, and `--limit` stops after that
many files. `filter KIND`, `crop`, and `sheet` take `--name`, a folder
under `commons/` such as `signatures` or `letterheads/cropped`. `filter`
and `crop` skip images already in their log, `out/filter_log.csv` or
`out/crop_log.csv`. `export KIND` writes to `datasets/KIND/` unless given
`--name`, skips images already exported unless given `--force`, and logs
each caption to `out/export_log.csv`. A contact sheet holds 25 rows of 8
thumbnails, each labelled with its file name.

## Downloading

A file is downloaded only if the licence code it carries on Wikimedia
Commons passes the licence filter. `--licences pd`, the default, keeps
public domain and CC0 only; `by` adds CC BY, and `all` keeps everything,
share-alike included. Images under 400 px on their longest side are not
downloaded (`--min-size`). SVGs are exempt: they are rendered as PNG at
1920 px wide, the width at which every file is requested. `--every N`
keeps only every Nth file that passes both filters, to spread a sample
across a large category. Each file kept gets a row in `manifest.csv` with
its source page, licence, author, credit line, and size; each file passed
over is listed in `skipped.csv` with the reason (file type, licence, or
size).

## Filtering and cropping

`filter` asks one yes-or-no question of every image in a folder and keeps
those answered yes. The questions are set in `QUESTIONS`, one per kind of
mark. `signature` asks for one handwritten signature by itself, in the
Latin alphabet, on a plain or paper ground, and rules out other scripts,
photographs, whole documents, lists, banknotes, and signatures with
drawings or printed text beside them. `on-paper` answers no only for a
signature on a painting or other artwork. `seal` and `letterhead` ask the
same for those kinds. Nothing is deleted.

`crop` asks at what percentage of the image height, from the top, the
printed letterhead ends, and cuts 3 points below it. An answer of 0 (no
letterhead) or from 61 to 79 is logged and the image left out; one of 80 or
more means the image is already all letterhead, and it is kept whole.

The model is `qwen3.8-27b-64k:latest`, with thinking off and temperature 0,
shown each image flattened onto white and reduced to 1024 px on its longest
side. Ollama is expected on the same machine; set the `OLLAMA_HOST`
environment variable to use one elsewhere. With the model fully on the GPU
(an RTX PRO 4000 Blackwell, 24 GB), `filter` took about one second per
image.

## Export

`KINDS` has one entry per kind of mark: the folder under `commons/` it is
taken from, a trigger word, and a caption template. Transparent images are
placed on white. The colour of the ground is read from the image's border,
or from the whole image for letterheads, whose scans may have a dark
surround; the colour of the mark is read from the pixels that differ from
the ground. Each is named with a plain word (black, grey, cream, red,
brown, blue, and so on) and goes into the caption. An image more than
three times as wide as it is tall, or the reverse, gets more of its own
ground along its long edges until it is within that proportion; its
longest side is then reduced to 1024 px or enlarged to 512 px if outside
that range. Nothing in `commons/` is changed.

The three kinds defined, each caption ending in its trigger word:

- Seals (`sglmk`): "a round embossed paper seal in {colour} with a scalloped
  edge and a ring of lettering around an emblem, on a {ground} background".
- Signatures (`sgntr`): "a handwritten signature in {colour} ink on a
  {ground} background".
- Letterheads (`lthd`), from `letterheads/cropped`, with the ground read
  from the whole image: "a printed letterhead at the top of a sheet of
  {ground} paper".

## Sources

All three sets come from Wikimedia Commons with the default licence filter.
Category sizes are as on 7 December 2026.

- Seals: `Category:Embossed sealing stamps`, 36,966 files. `download
  "Category:Embossed sealing stamps" --name seals --every 70 --min-size
  150` fetched 529. These are Siegelmarken: embossed paper seals used from
  about 1850 by authorities, lawyers, notaries, and firms to close their
  post, mostly German and Austrian. One was set aside by hand, leaving 528.
  All are under 512 px on their longest side and are enlarged to 512.
- Signatures: `Category:PD signature`, 13,856 files. `download "Category:PD
  signature" --name signatures --every 10` fetched 934, followed by `filter
  signature` and `filter on-paper`. Set aside by hand afterwards were
  signatures whose file names are in a non-Latin script, and one series of
  25 painters' signatures photographed on their canvases. 528 remain, 407
  of them captioned as black ink and 479 as on a white ground.
- Letterheads: `Category:Letterheads`, 906 files. `download
  "Category:Letterheads" --name letterheads` fetched 559, and `crop` gave
  499 strips. Most are commercial letterheads of about 1880 to 1920; some
  are of public bodies.

## Training

Three LoRAs on FLUX.2-dev, one per set, were trained with AI Toolkit on a
96 GB card (an NVIDIA RTX PRO 6000), using `flux2-lora-seals.yaml`,
`flux2-lora-signatures.yaml`, and `flux2-lora-letterheads.yaml`. Each has
the settings of `notebooks/flux2-lora.yaml` except for its dataset, steps,
resolutions, and samples. Seals: 2,000 steps at 512. Signatures: 3,000
steps at 512, 768, and 1024. Letterheads: 3,000 steps at 768 and 1024, at
about 2.2 seconds per step. A save every 250 steps was kept, with samples
from three caption-worded prompts and the trigger word alone. The trained
weights are copied back into `lora/`. The changes AI Toolkit needed on the
training machine are those in `notebooks/README.md`.

Before training, FLUX.2-dev answered the seal prompts with flat,
single-colour moulded discs. By step 250 the samples had the form of the
training set: a pale scalloped rim, a coloured field, an emblem in relief.
Because each caption describes the mark in full, the trigger word alone
produces unrelated images; prompts use the caption's wording with the
trigger word at the end.
