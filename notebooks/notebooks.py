#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["opencv-python-headless>=4.9", "numpy>=1.26", "Pillow>=10", "ollama>=0.4"]
# ///
"""
notebooks.py — turn captured notebook pages into diffusion training sets, and generate new pages.

Two collections, two training sets: the paper notebooks (types lined and
grid, scanned into processed/, trigger word pprbk) and the e-ink tablet
notebooks (type digital, in digital/, trigger word nbk).

Stages (each is resumable and skips pages already done):

  process   scans/ frames  ->  cropped, flattened pages         processed/nbNNN/nbNNN_pPPP.png
  sheet     processed/   ->  one contact sheet per notebook    out/sheets/nbNNN.png
  export    processed/ + digital/  ->  training set            datasets/NAME/*.png + *.txt
            (--only paper: processed/ alone; --only digital: digital/ alone)
  caption   datasets/SOURCE  ->  the same pages, each described  datasets/NAME/*.png + *.txt
  generate  ask ComfyUI for a new page                       out/pages/YYYYMMDD-HHMMSS.png
  status    show how many pages each stage has completed

Capture is done by capture.sh. Training (a FLUX.2-dev LoRA per set) is done
with AI-Toolkit on a GPU node, not here: flux2-lora.yaml for the e-ink tablet
set, flux2-lora-paper.yaml for the paper set. Generation goes through a
running ComfyUI with a LoRA loaded. Everything runs locally.
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Configuration — change these for a different camera, rig, or paper
# ---------------------------------------------------------------------------

# Crop, in pixels of the full camera frame (V4K: 3264 x 2448), as left, top,
# right, bottom. Set after the first capture session: run
#   notebooks.py process --preview scans/nb001/nb001_p001.png
# and adjust until the box sits just inside the page edges.
CROP = (200, 100, 3064, 2348)

# Small rotation applied after cropping, in degrees, positive = anticlockwise.
# With a registration jig this is usually 0.
ROTATE = 0.0

# Lighting correction. The page background is estimated with a blur of this
# size (odd number of pixels) and the image is divided by it. Larger = gentler.
# STRENGTH blends between the original (0.0) and fully flattened (1.0);
# less than 1.0 keeps some of the paper tone and gutter shadow.
BACKGROUND_BLUR = 151
BACKGROUND_STRENGTH = 0.7

# Pages whose sharpness (variance of the Laplacian) is below this are
# flagged on the contact sheet. Read process_log.csv after the first
# notebook to see what typical values are, then set this just under them.
BLUR_THRESHOLD = 100.0

# Contact sheet: thumbnail width in pixels and number of columns.
SHEET_THUMB = 300
SHEET_COLS = 8

# Export. Long side of each training image, and the caption written for each
# paper type the manifest may use. FLUX takes sentences better than tags;
# the trigger word at the end is what the prompt uses later. Each collection
# is its own training set with its own trigger word: TRIGGER_PAPER for the
# paper notebooks (lined and grid), TRIGGER_DIGITAL for the e-ink tablet
# notebooks (digital). Set SPLIT_SPREADS to True to cut each scanned spread
# into two single pages (digital pages are never split).
EXPORT_SIZE = 1024
TRIGGER_PAPER = "pprbk"
TRIGGER_DIGITAL = "nbk"
TRIGGERS = {"lined": TRIGGER_PAPER, "grid": TRIGGER_PAPER, "digital": TRIGGER_DIGITAL}
CAPTIONS = {
    "lined": f"a double-page spread of a lined paper notebook with handwritten notes in ink, {TRIGGER_PAPER}",
    "grid": f"a double-page spread of a squared paper notebook with handwritten notes in ink, {TRIGGER_PAPER}",
    "digital": f"a single page of handwritten notes in black ink on a pale grey squared e-ink tablet, {TRIGGER_DIGITAL}",
}

SPLIT_SPREADS = False

# Caption. Each page gets one sentence: how full it is, then what is drawn
# on it, then the trigger word for its collection. How full is measured
# from the image, in one of two ways. For e-ink tablet pages, whose
# background is always the same, the page is divided into FULLNESS_GRID
# cells (rows, columns), a cell counts as written in when more than
# FULLNESS_CELL of its pixels are darker than FULLNESS_INK, and the share
# of such cells picks the wording from FULLNESS (upper limit, wording).
# For paper pages, whose tone varies with the paper and the lighting, the
# paper's tone is taken as the median grey of the page, and a pixel counts
# as ink when it is darker than PAPER_FULLNESS_INK times that tone. A strip
# PAPER_FULLNESS_EDGE wide (as a share of the page) is ignored on every
# side, where a scan may have a dark surround. The rest is divided into
# cells and worded as for the tablet pages. What is drawn is listed by a
# local vision model through Ollama. The sentence says what is on the page
# and leaves out how the page looks, so that the look is what the trigger
# word comes to stand for.
FULLNESS_INK = 60
FULLNESS_GRID = (16, 12)
FULLNESS_CELL = 0.004
FULLNESS = [(0.01, "blank"), (0.2, "a few lines"), (0.5, "partly filled"), (1.01, "densely filled")]
PAPER_FULLNESS_INK = 0.6
PAPER_FULLNESS_EDGE = 0.03

# The address can be set for one run with the OLLAMA_HOST environment variable,
# for an Ollama on another machine.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
CAPTION_MODEL = "qwen3.8-27b-64k:latest"
CAPTION_SYSTEM = """You are helping to caption images used to train an image model. Each image is one page of handwritten notes.

List what is drawn on the page, as one phrase of at most 25 words that begins with the word "with".

- Choose from: a heading, a typed heading in a black box, a bulleted list, a numbered list, two columns, arrows, brackets, underlining, boxed words, circled words, a dividing line, a diagram, a sketch, a table, crossed-out text.
- You may say where an element is, such as "in the upper right".
- If none of these are on the page, output exactly: none

Rules:
- Do not read, quote, transcribe, or summarise any of the writing, and do not mention its topic.
- Mention an element only if it is drawn on the page, never because the writing refers to it.
- Do not say how full the page is, and do not describe the handwriting, the pen, the grid, the background colour, or the device.
- Output only the phrase, in lower case, with no full stop."""
# CAPTION_SYSTEM is for e-ink tablet pages; paper pages (lined and grid) get
# CAPTION_SYSTEM_PAPER, which describes the image as a spread (or a page,
# with SPLIT_SPREADS) and has no typed headings.
PAPER_IMAGE = "one page of a paper notebook" if SPLIT_SPREADS else "a double-page spread of a paper notebook"
CAPTION_SYSTEM_PAPER = f"""You are helping to caption images used to train an image model. Each image is {PAPER_IMAGE}, with handwritten notes.

List what is drawn on the page, as one phrase of at most 25 words that begins with the word "with".

- Choose from: a heading, a bulleted list, a numbered list, two columns, arrows, brackets, underlining, boxed words, circled words, a dividing line, a diagram, a sketch, a table, crossed-out text.
- You may say where an element is, such as "in the upper right".
- If none of these are on the page, output exactly: none

Rules:
- Do not read, quote, transcribe, or summarise any of the writing, and do not mention its topic.
- Mention an element only if it is drawn on the page, never because the writing refers to it.
- Do not say how full the page is, and do not describe the handwriting, the pen, the paper, its ruling, the binding, or the photograph.
- Output only the phrase, in lower case, with no full stop."""
CAPTION_USER = "List what is drawn on this page."

# Printed at the end of an export or caption run that handled paper pages.
PAPER_REMINDER = """paper pages: check three settings against the first scanned notebook —
  CROP (see `process --preview`), the paper fullness settings, and SPLIT_SPREADS.
  `caption --limit 10` prints ten captions with the share measured for each."""

# Generate. A ComfyUI text-to-image workflow saved in API format (Workflow
# menu -> Export (API)) with the LoRA loaded. Each LoRA has its own exported
# workflow, beside the script: WORKFLOW is the one used by default, and
# `generate --workflow FILE` names another. The script sends it to a
# running ComfyUI with the prompt and a fresh seed filled in; the node ids
# below must match the exported file.
# In ComfyUI's FLUX.2 workflows the seed is the "noise_seed" input of a
# RandomNoise node; in a KSampler workflow it is "seed".
COMFY_URL = "http://localhost:8188"
WORKFLOW = "flux2-notebooks-api.json"
PROMPT = CAPTIONS["lined"]
PROMPT_NODE = "6"            # id of the CLIPTextEncode node holding the prompt
SEED_NODE = "25"             # id of the node holding the seed
SEED_INPUT = "noise_seed"    # name of that node's seed input

# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "notebooks.csv"

D = {
    "scans": ROOT / "scans",
    "digital": ROOT / "digital",
    "processed": ROOT / "processed",
    "datasets": ROOT / "datasets",
    "lora": ROOT / "lora",
    "out": ROOT / "out",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def load_manifest() -> dict[str, str]:
    """notebook id -> paper type, from notebooks.csv."""
    if not MANIFEST.exists():
        die(
            f"{MANIFEST.name} not found next to the script. Copy notebooks.example.csv to "
            f"{MANIFEST.name} and add one row per notebook."
        )
    types: dict[str, str] = {}
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            nb_id, nb_type = row["id"].strip(), row["type"].strip()
            if nb_type not in CAPTIONS:
                die(f"{MANIFEST.name}: {nb_id} has type '{nb_type}', expected one of {tuple(CAPTIONS)}")
            types[nb_id] = nb_type
    return types


def notebook_dirs(parent: Path, only: str | None = None) -> list[Path]:
    dirs = sorted(p for p in parent.glob("*") if p.is_dir())
    if only:
        dirs = [p for p in dirs if p.name == only]
    return dirs


def pages(nb_dir: Path) -> list[Path]:
    return sorted(nb_dir.glob("*.png"))


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def log_row(name: str, header: list[str], row: list) -> None:
    p = D["out"] / f"{name}_log.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def fmt(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def resize_long_side(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    scale = size / max(w, h)
    return img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)


def fullness(path: Path) -> tuple[float, str]:
    """Share of the page that is written in (0 to 1), and the wording for it."""
    ink = np.asarray(Image.open(path).convert("L")) < FULLNESS_INK
    h, w = ink.shape
    rows, cols = FULLNESS_GRID
    used = sum(
        ink[r * h // rows : (r + 1) * h // rows, c * w // cols : (c + 1) * w // cols].mean() > FULLNESS_CELL
        for r in range(rows)
        for c in range(cols)
    )
    share = used / (rows * cols)
    return share, next(word for limit, word in FULLNESS if share < limit)


def paper_fullness(path: Path) -> tuple[float, str]:
    """As fullness, for a paper page: ink is measured against the paper's own tone."""
    grey = np.asarray(Image.open(path).convert("L"))
    h, w = grey.shape
    dy, dx = round(h * PAPER_FULLNESS_EDGE), round(w * PAPER_FULLNESS_EDGE)
    grey = grey[dy : h - dy, dx : w - dx]
    ink = grey < PAPER_FULLNESS_INK * float(np.median(grey))
    h, w = ink.shape
    rows, cols = FULLNESS_GRID
    used = sum(
        ink[r * h // rows : (r + 1) * h // rows, c * w // cols : (c + 1) * w // cols].mean() > FULLNESS_CELL
        for r in range(rows)
        for c in range(cols)
    )
    share = used / (rows * cols)
    return share, next(word for limit, word in FULLNESS if share < limit)


def notebook_id(stem: str) -> str:
    """nb003_p041a -> nb003: the part of a page's file stem before '_p'."""
    return stem.partition("_p")[0]


# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------


def crop_and_rotate(img: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = CROP
    img = img[y0:y1, x0:x1]
    if ROTATE:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ROTATE, 1.0)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return img


def flatten_lighting(img: np.ndarray) -> np.ndarray:
    """Even out illumination across the page without changing ink or colour.

    Works on lightness only: estimates the page background with a large
    blur, divides by it, and blends the result with the original.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    bg = cv2.GaussianBlur(L, (BACKGROUND_BLUR, BACKGROUND_BLUR), 0)
    bg = np.maximum(bg, 1.0)
    flat = L / bg * float(np.percentile(bg, 95))
    lab[:, :, 0] = np.clip((1 - BACKGROUND_STRENGTH) * L + BACKGROUND_STRENGTH * flat, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_process(args) -> None:
    if args.preview:
        src = Path(args.preview)
        if not src.exists():
            die(f"{src} not found")
        img = cv2.imread(str(src))
        x0, y0, x1, y1 = CROP
        boxed = img.copy()
        cv2.rectangle(boxed, (x0, y0), (x1, y1), (0, 0, 255), 6)
        out = D["out"] / "preview_crop.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), boxed)
        cv2.imwrite(str(D["out"] / "preview_processed.png"), flatten_lighting(crop_and_rotate(img)))
        print(f"wrote {out.relative_to(ROOT)} (crop box) and out/preview_processed.png — adjust CROP and rerun")
        return

    nbs = notebook_dirs(D["scans"], args.notebook)
    if not nbs:
        die("nothing in scans/ — run capture.sh first")
    todo = [
        (nb, p)
        for nb in nbs
        for p in pages(nb)
        if args.force or not (D["processed"] / nb.name / p.name).exists()
    ]
    print(f"process: {len(todo)} pages to do across {len(nbs)} notebooks")
    t_all = time.time()
    for i, (nb, p) in enumerate(todo, 1):
        t0 = time.time()
        img = cv2.imread(str(p))
        if img is None:
            die(f"could not read {p}")
        img = flatten_lighting(crop_and_rotate(img))
        out = D["processed"] / nb.name / p.name
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        sharp = sharpness(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        log_row("process", ["page", "sharpness", "seconds"], [p.stem, f"{sharp:.1f}", f"{time.time() - t0:.2f}"])
        flag = "  <-- blurry?" if sharp < BLUR_THRESHOLD else ""
        eta = (time.time() - t_all) / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {p.stem}  sharpness={sharp:7.1f}  eta {fmt(eta)}{flag}", flush=True)
    print("process complete")


def stage_sheet(args) -> None:
    nbs = notebook_dirs(D["processed"], args.notebook)
    if not nbs:
        die("nothing in processed/ — run process first")
    sharp_by_page: dict[str, float] = {}
    log = D["out"] / "process_log.csv"
    if log.exists():
        with log.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sharp_by_page[row["page"]] = float(row["sharpness"])
    sheets = D["out"] / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for nb in nbs:
        out = sheets / f"{nb.name}.png"
        if out.exists() and not args.force:
            continue
        ps = pages(nb)
        if not ps:
            continue
        first = Image.open(ps[0])
        th_w = SHEET_THUMB
        th_h = round(first.height * th_w / first.width)
        rows = -(-len(ps) // SHEET_COLS)
        sheet = Image.new("RGB", (SHEET_COLS * th_w, rows * (th_h + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, p in enumerate(ps):
            x, y = (k % SHEET_COLS) * th_w, (k // SHEET_COLS) * (th_h + 20)
            sheet.paste(Image.open(p).resize((th_w, th_h)), (x, y))
            flagged = sharp_by_page.get(p.stem, BLUR_THRESHOLD) < BLUR_THRESHOLD
            if flagged:
                draw.rectangle([x, y, x + th_w - 1, y + th_h - 1], outline="red", width=6)
            draw.text((x + 4, y + th_h + 2), p.stem + ("  BLUR" if flagged else ""), fill="red" if flagged else "black")
        sheet.save(out)
        print(f"wrote out/sheets/{nb.name}.png ({len(ps)} pages)")


def stage_export(args) -> None:
    types = load_manifest()
    name = args.name or datetime.now().strftime("%Y%m%d")
    dest = D["datasets"] / name
    dest.mkdir(parents=True, exist_ok=True)

    sources: list[tuple[Path, bool]] = []       # (notebook dir, is_scan)
    if args.only != "digital":
        sources += [(nb, True) for nb in notebook_dirs(D["processed"], args.notebook)]
    if args.only != "paper":
        sources += [(nb, False) for nb in notebook_dirs(D["digital"], args.notebook)]
    if args.only == "paper" and not any(pages(nb) for nb, _ in sources):
        die("--only paper: no pages in processed/ — run process first")
    if args.only == "digital" and not any(pages(nb) for nb, _ in sources):
        die("--only digital: no pages in digital/")
    if not sources:
        die("nothing in processed/ or digital/")

    n_written = n_skipped = n_paper = 0
    for nb, is_scan in sources:
        if nb.name not in types:
            die(f"{nb.name} is not in {MANIFEST.name}")
        caption = CAPTIONS[types[nb.name]]
        for p in pages(nb):
            n_paper += is_scan
            img = Image.open(p).convert("RGB")
            halves = [img]
            if is_scan and SPLIT_SPREADS:
                w, h = img.size
                halves = [img.crop((0, 0, w // 2, h)), img.crop((w // 2, 0, w, h))]
            for j, half in enumerate(halves):
                stem = p.stem if len(halves) == 1 else f"{p.stem}{'ab'[j]}"
                out_png = dest / f"{stem}.png"
                if out_png.exists() and not args.force:
                    n_skipped += 1
                    continue
                resize_long_side(half, EXPORT_SIZE).save(out_png)
                (dest / f"{stem}.txt").write_text(caption + "\n", encoding="utf-8")
                n_written += 1
        print(f"  {nb.name}: {caption}", flush=True)
    print(f"export: {n_written} written, {n_skipped} already present, in datasets/{name}/")
    if n_paper:
        print(PAPER_REMINDER)


def stage_caption(args) -> None:
    """A described copy of a dataset: the same images, one sentence per page.

    Copies each image from datasets/SOURCE to datasets/NAME and writes a
    sentence about its layout: how full it is, measured from the image, and
    what is drawn on it, listed by the vision model. Each page's notebook is
    looked up in the manifest, and its type sets the wording, the measure of
    fullness, the instruction to the model, and the trigger word. --limit N
    does N pages spread evenly across the set, for checking the captions
    first.
    """
    import shutil

    import ollama

    if not args.source or not args.name:
        die("caption needs --source (the dataset to describe) and --name (the dataset to write)")
    src, dest = D["datasets"] / args.source, D["datasets"] / args.name
    if src == dest:
        die("--source and --name must be different datasets")
    if not src.is_dir() or not pages(src):
        die(f"no images in datasets/{args.source}/")
    dest.mkdir(parents=True, exist_ok=True)

    todo = [p for p in pages(src) if args.force or not (dest / f"{p.stem}.txt").exists()]
    remaining = len(todo)
    if args.limit and args.limit < len(todo):
        todo = todo[:: len(todo) // args.limit][: args.limit]
    types = load_manifest()
    for p in todo:
        if notebook_id(p.stem) not in types:
            die(f"{p.name}: notebook {notebook_id(p.stem)} is not in {MANIFEST.name}")
    print(f"caption: {len(todo)} pages to do ({remaining} without a caption in datasets/{args.name}/)")

    unit = "a page" if SPLIT_SPREADS else "a double-page spread"
    paper = {"lined": "lined paper", "grid": "squared paper"}
    client = ollama.Client(host=OLLAMA_HOST)
    t_all = time.time()
    n_paper = 0
    for i, p in enumerate(todo, 1):
        t0 = time.time()
        nb_type = types[notebook_id(p.stem)]
        is_paper = nb_type in paper
        n_paper += is_paper
        share, full = paper_fullness(p) if is_paper else fullness(p)
        if full == "blank":
            text = f"a blank {unit.removeprefix('a ')} of {paper[nb_type]}" if is_paper else "a blank page"
        else:
            last_err: Exception | None = None
            drawn = ""
            for attempt in range(1, 4):
                try:
                    r = client.chat(
                        model=CAPTION_MODEL,
                        messages=[
                            {"role": "system", "content": CAPTION_SYSTEM_PAPER if is_paper else CAPTION_SYSTEM},
                            {"role": "user", "content": CAPTION_USER, "images": [str(p)]},
                        ],
                        think=False,
                        options={"temperature": 0.2, "num_ctx": 8192},
                    )
                    drawn = " ".join((r.message.content or "").split()).strip("\"'`").rstrip(".").lower()
                    if drawn:
                        break
                    last_err = RuntimeError("empty reply")
                except Exception as e:  # noqa: BLE001
                    last_err = e
                print(f"    attempt {attempt} failed: {last_err}; retrying in {10 * attempt}s", flush=True)
                time.sleep(10 * attempt)
            if not drawn:
                die(f"no caption for {p.name} after 3 attempts: {last_err}")
            if is_paper:
                text = f"{unit} of handwritten notes on {paper[nb_type]}, {full}"
            else:
                text = f"a page of handwritten notes, {full}"
            if drawn != "none":
                text += ", " + (drawn if drawn.startswith("with ") else f"with {drawn}")

        if not (dest / p.name).exists():
            shutil.copy2(p, dest / p.name)
        (dest / f"{p.stem}.txt").write_text(f"{text}, {TRIGGERS[nb_type]}\n", encoding="utf-8")
        dt = time.time() - t0
        log_row("caption", ["page", "seconds", "written_share", "caption"], [p.stem, f"{dt:.1f}", f"{share:.2f}", text])
        eta = (time.time() - t_all) / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {p.stem}  {dt:4.1f}s  written {share:.2f}  eta {fmt(eta)}\n    {text}", flush=True)
    print(f"caption: done, in datasets/{args.name}/ (captions also in out/caption_log.csv)")
    if n_paper:
        print(PAPER_REMINDER)


def stage_generate(args) -> None:
    """One new page from ComfyUI.

    Talks to ComfyUI's HTTP API: submits WORKFLOW with the prompt and a
    random seed filled in, waits for the result, and saves it. ComfyUI must
    be running with FLUX.2 and the LoRA available.
    """
    import json
    import random
    import urllib.request

    wf_name = args.workflow or WORKFLOW
    wf_path = ROOT / wf_name
    if not wf_path.exists():
        die(f"{wf_name} not found — export the ComfyUI workflow in API format next to the script")
    workflow = json.loads(wf_path.read_text(encoding="utf-8"))
    for node, field in ((PROMPT_NODE, "text"), (SEED_NODE, SEED_INPUT)):
        if node not in workflow:
            die(f"node {node} is not in {wf_name} — check PROMPT_NODE / SEED_NODE")
        if field not in workflow[node]["inputs"]:
            die(f"node {node} in {wf_name} has no '{field}' input — check the node ids and SEED_INPUT")

    out_dir = D["out"] / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = args.prompt or PROMPT
    seed = random.randrange(2**32)

    def api(path: str, data: bytes | None = None):
        req = urllib.request.Request(COMFY_URL + path, data=data, headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    workflow[PROMPT_NODE]["inputs"]["text"] = prompt
    workflow[SEED_NODE]["inputs"][SEED_INPUT] = seed

    prompt_id = json.loads(api("/prompt", json.dumps({"prompt": workflow}).encode()))["prompt_id"]
    t0 = time.time()
    while True:
        history = json.loads(api(f"/history/{prompt_id}"))
        if prompt_id in history:
            break
        if time.time() - t0 > 600:
            die("ComfyUI did not finish within 10 minutes")
        time.sleep(2)
    outputs = history[prompt_id]["outputs"]
    images = [im for node in outputs.values() for im in node.get("images", [])]
    if not images:
        die("ComfyUI returned no image — does the workflow end in a Save Image node?")
    im = images[0]
    data = api(f"/view?filename={im['filename']}&subfolder={im.get('subfolder', '')}&type={im.get('type', 'output')}")

    out = out_dir / (datetime.now().strftime("%Y%m%d-%H%M%S") + ".png")
    out.write_bytes(data)
    log_row("generate", ["file", "prompt", "seed", "seconds"], [out.name, prompt, seed, f"{time.time() - t0:.0f}"])
    print(f"wrote out/pages/{out.name}")


def stage_status(args) -> None:
    def count(parent: Path) -> dict[str, int]:
        return {nb.name: len(pages(nb)) for nb in notebook_dirs(parent)}

    scans, proc, dig = count(D["scans"]), count(D["processed"]), count(D["digital"])
    print(f"{'notebook':10s} {'scans':>7s} {'proc':>7s} {'sheet':>7s} {'digital':>7s}")
    for nb in sorted(set(scans) | set(proc) | set(dig)):
        sheet = "yes" if (D["out"] / "sheets" / f"{nb}.png").exists() else "-"
        cell = lambda d: str(d[nb]) if nb in d else "-"
        print(f"{nb:10s} {cell(scans):>7s} {cell(proc):>7s} {sheet:>7s} {cell(dig):>7s}")
    for ds in notebook_dirs(D["datasets"]):
        print(f"dataset {ds.name}: {len(pages(ds))} images")
    gen = sorted((D["out"] / "pages").glob("*.png")) if (D["out"] / "pages").exists() else []
    print(f"generated pages: {len(gen)}" + (f", last {gen[-1].name}" if gen else ""))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["process", "sheet", "export", "caption", "generate", "status"])
    ap.add_argument("--notebook", help="restrict to one notebook id, e.g. nb003")
    ap.add_argument("--force", action="store_true", help="redo pages even if output exists")
    ap.add_argument("--preview", metavar="FRAME", help="process: draw the crop box on one scanned frame and stop")
    ap.add_argument(
        "--only",
        choices=["paper", "digital"],
        help="export: one collection alone, paper (processed/, trigger pprbk) or digital (digital/, trigger nbk)",
    )
    ap.add_argument("--name", help="export, caption: dataset folder to write (export default: today's date)")
    ap.add_argument("--source", help="caption: dataset folder to describe, e.g. digital-v1")
    ap.add_argument("--limit", type=int, help="caption: do only this many pages, spread across the set")
    ap.add_argument("--prompt", help="generate: override the prompt")
    ap.add_argument(
        "--workflow",
        metavar="FILE",
        help=f"generate: exported ComfyUI workflow to send, beside the script; each LoRA has its own (default: {WORKFLOW})",
    )
    args = ap.parse_args()
    for d in D.values():
        d.mkdir(exist_ok=True)
    {
        "process": stage_process,
        "sheet": stage_sheet,
        "export": stage_export,
        "caption": stage_caption,
        "generate": stage_generate,
        "status": stage_status,
    }[args.stage](args)


if __name__ == "__main__":
    main()
