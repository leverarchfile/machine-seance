#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["opencv-python-headless>=4.9", "numpy>=1.26", "Pillow>=10"]
# ///
"""
notebooks.py — turn captured notebook pages into a diffusion training set, and generate new pages.

Stages (each is resumable and skips pages already done):

  process   raw/ frames  ->  cropped, flattened pages          processed/nbNNN/nbNNN_pPPP.png
  sheet     processed/   ->  one contact sheet per notebook    out/sheets/nbNNN.png
  export    processed/ + supernote/  ->  training set          datasets/NAME/*.png + *.txt
  generate  ask ComfyUI for a new page from the last one     out/pages/YYYYMMDD-HHMMSS.png
  status    show how many pages each stage has completed

Capture is done by capture.sh. Training (a FLUX.1-dev LoRA) is done with
AI-Toolkit and flux-lora.yaml on a GPU node, not here. Generation goes through
a running ComfyUI with the LoRA loaded. Everything runs locally.
"""

import argparse
import csv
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
#   notebooks.py process --preview raw/nb001/nb001_p001.png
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
# the trigger word at the end is what the prompt uses later. Set
# SPLIT_SPREADS to True to cut each scanned spread into two single pages
# (digital pages are never split).
EXPORT_SIZE = 1024
TRIGGER = "nbk"
CAPTIONS = {
    "lined": f"a double-page spread of a lined paper notebook with handwritten notes in ink, {TRIGGER}",
    "grid": f"a double-page spread of a squared paper notebook with handwritten notes in ink, {TRIGGER}",
    "digital": f"a single page of handwritten notes in black ink on a pale grey e-ink tablet, {TRIGGER}",
}

SPLIT_SPREADS = False

# Generate. A ComfyUI workflow saved in API format (Workflow menu -> Export
# (API)) with the LoRA loaded, a prompt node, and a Load Image node. The
# script sends it to a running ComfyUI, replacing the prompt and the input
# image; the node ids below must match the exported file.
COMFY_URL = "http://localhost:8188"
WORKFLOW = "flux-notebooks-api.json"
PROMPT = CAPTIONS["lined"]
PROMPT_NODE = "6"            # id of the CLIPTextEncode node holding the prompt
IMAGE_NODE = "10"            # id of the LoadImage node (img2img from the last page)
DENOISE_NODE = "3"           # id of the KSampler node; its "denoise" sets the drift
DENOISE = 0.35               # how far each page drifts from the last

# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "notebooks.csv"

D = {
    "raw": ROOT / "raw",
    "supernote": ROOT / "supernote",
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

    nbs = notebook_dirs(D["raw"], args.notebook)
    if not nbs:
        die("nothing in raw/ — run capture.sh first")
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
    sources += [(nb, True) for nb in notebook_dirs(D["processed"], args.notebook)]
    sources += [(nb, False) for nb in notebook_dirs(D["supernote"], args.notebook)]
    if not sources:
        die("nothing in processed/ or supernote/")

    n_written = n_skipped = 0
    for nb, is_scan in sources:
        if nb.name not in types:
            die(f"{nb.name} is not in {MANIFEST.name}")
        caption = CAPTIONS[types[nb.name]]
        for p in pages(nb):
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


def stage_generate(args) -> None:
    """One new page from ComfyUI, seeded by the last generated page.

    Talks to ComfyUI's HTTP API: uploads the last page, submits WORKFLOW with
    the prompt, image and denoise filled in, waits for the result, and saves
    it. ComfyUI must be running with FLUX and the LoRA available.
    """
    import json
    import random
    import urllib.request

    wf_path = ROOT / WORKFLOW
    if not wf_path.exists():
        die(f"{WORKFLOW} not found — export the ComfyUI workflow in API format next to the script")
    workflow = json.loads(wf_path.read_text(encoding="utf-8"))
    for node in (PROMPT_NODE, IMAGE_NODE, DENOISE_NODE):
        if node not in workflow:
            die(f"node {node} is not in {WORKFLOW} — check PROMPT_NODE / IMAGE_NODE / DENOISE_NODE")

    out_dir = D["out"] / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    previous = sorted(out_dir.glob("*.png"))
    prompt = args.prompt or PROMPT

    def api(path: str, data: bytes | None = None, content_type: str = "application/json"):
        req = urllib.request.Request(COMFY_URL + path, data=data, headers={"Content-Type": content_type} if data else {})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    # Seed image: the last page, uploaded to ComfyUI's input folder.
    # With --fresh or no previous page, full denoise from a blank white page.
    if previous and not args.fresh:
        seed_img, denoise, source = previous[-1], DENOISE, previous[-1].name
    else:
        seed_img = D["out"] / "blank.png"
        if not seed_img.exists():
            Image.new("RGB", (EXPORT_SIZE, EXPORT_SIZE), "white").save(seed_img)
        denoise, source = 1.0, ""
    boundary = "----notebooks"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{seed_img.name}\"\r\n"
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + seed_img.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    uploaded = json.loads(api("/upload/image", body, f"multipart/form-data; boundary={boundary}"))["name"]

    workflow[PROMPT_NODE]["inputs"]["text"] = prompt
    workflow[IMAGE_NODE]["inputs"]["image"] = uploaded
    workflow[DENOISE_NODE]["inputs"]["denoise"] = denoise
    workflow[DENOISE_NODE]["inputs"]["seed"] = random.randrange(2**32)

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
    log_row("generate", ["file", "prompt", "from", "denoise", "seconds"], [out.name, prompt, source, denoise, f"{time.time() - t0:.0f}"])
    print(f"wrote out/pages/{out.name}")


def stage_status(args) -> None:
    def count(parent: Path) -> dict[str, int]:
        return {nb.name: len(pages(nb)) for nb in notebook_dirs(parent)}

    raw, proc, sn = count(D["raw"]), count(D["processed"]), count(D["supernote"])
    print(f"{'notebook':10s} {'raw':>5s} {'proc':>5s} {'sheet':>5s}")
    for nb in sorted(set(raw) | set(proc)):
        sheet = "yes" if (D["out"] / "sheets" / f"{nb}.png").exists() else "-"
        print(f"{nb:10s} {raw.get(nb, 0):5d} {proc.get(nb, 0):5d} {sheet:>5s}")
    for nb, n in sn.items():
        print(f"{nb:10s} {'-':>5s} {n:5d} {'-':>5s}")
    for ds in notebook_dirs(D["datasets"]):
        print(f"dataset {ds.name}: {len(pages(ds))} images")
    gen = sorted((D["out"] / "pages").glob("*.png")) if (D["out"] / "pages").exists() else []
    print(f"generated pages: {len(gen)}" + (f", last {gen[-1].name}" if gen else ""))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["process", "sheet", "export", "generate", "status"])
    ap.add_argument("--notebook", help="restrict to one notebook id, e.g. nb003")
    ap.add_argument("--force", action="store_true", help="redo pages even if output exists")
    ap.add_argument("--preview", metavar="FRAME", help="process: draw the crop box on one raw frame and stop")
    ap.add_argument("--name", help="export: dataset folder name (default: today's date)")
    ap.add_argument("--prompt", help="generate: override the prompt")
    ap.add_argument("--fresh", action="store_true", help="generate: start from nothing rather than the last page")
    args = ap.parse_args()
    for d in D.values():
        d.mkdir(exist_ok=True)
    {
        "process": stage_process,
        "sheet": stage_sheet,
        "export": stage_export,
        "generate": stage_generate,
        "status": stage_status,
    }[args.stage](args)


if __name__ == "__main__":
    main()
