#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["Pillow>=10", "ollama>=0.4", "numpy>=1.26"]
# ///
"""
attestation.py — gather marks of attestation (seals, signatures, letterheads) from Wikimedia Commons.

Stages (download, filter and crop are resumable and skip what is already done):

  tree      show a category's subcategories and how many files each holds
  list      count a category's files by licence and size; download nothing
  download  Commons category  ->  freely usable images              commons/NAME/
  filter    a local vision model sets aside what fails a question   commons/NAME/rejected/
  crop      a local vision model cuts the letterhead from each letter  commons/NAME/cropped/
  sheet     contact sheets of a folder under commons/               out/sheets/NAME_NN.png
  export    a collected set  ->  training set, sized and captioned  datasets/KIND/*.png + *.txt

  uv run attestation.py tree "Category:Sealing stamps"
  uv run attestation.py list "Category:PD signature"
  uv run attestation.py download "Category:Embossed sealing stamps" --name seals --every 70 --min-size 150
  uv run attestation.py download "Category:PD signature" --name signatures --every 10
  uv run attestation.py filter signature --name signatures
  uv run attestation.py filter on-paper --name signatures
  uv run attestation.py download "Category:Letterheads" --name letterheads
  uv run attestation.py crop --name letterheads
  uv run attestation.py sheet --name letterheads/cropped
  uv run attestation.py export seals

download writes commons/NAME/manifest.csv, recording for every file kept its
Commons page, licence, and author. Files whose licence is not accepted, or
which are too small, are listed in commons/NAME/skipped.csv and not downloaded.
Those two files stay beside the images. What filter, crop and export did is
logged to out/filter_log.csv, out/crop_log.csv and out/export_log.csv.

filter and crop use a vision model through Ollama, on this machine unless the
OLLAMA_HOST environment variable names another. filter moves images that fail
the question for their kind into commons/NAME/rejected/ (nothing is deleted).
crop writes the top of each letter, down to where the model says the printed
letterhead ends, into commons/NAME/cropped/.

export makes one training set per kind of mark, for a LoRA trained with
AI Toolkit: each image is put on an opaque ground, kept within a range of sizes
and proportions, and given a caption that names its colours and ends in the
trigger word for its kind. Nothing in commons/ is changed.

Training (FLUX.2-dev LoRAs) is done with AI Toolkit and the three
flux2-lora-*.yaml configs on a GPU node, not here. The trained weights are
copied back into lora/.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API = "https://commons.wikimedia.org/w/api.php"

# Wikimedia asks every script to identify itself with a name and a contact URL or address.
USER_AGENT = "machine-seance (https://github.com/leverarchfile/machine-seance)"

# Which licences to keep, matched against the machine-readable licence code
# Commons gives each file (e.g. "pd", "cc0", "cc-by-4.0", "cc-by-sa-3.0").
#   pd     public domain and CC0 only: no conditions
#   by     also CC BY: usable, but the author must be credited (see manifest)
#   all    everything on Commons, including share-alike licences
LICENCES = {
    "pd": r"^(pd|cc0|cc-pd)",
    "by": r"^(pd|cc0|cc-pd|cc-by-\d)",
    "all": r".*",
}

# Longest side requested, in pixels. SVGs (most signatures) are rendered to
# PNG at this width by Commons; photographs are scaled down to it.
WIDTH = 1920

# Images whose longest side is under this many pixels are not downloaded
# (SVGs are exempt: they are vector files and render at WIDTH).
MIN_SIDE = 400

# Contact sheets: thumbnail cell size in pixels, columns, and rows per sheet.
SHEET_THUMB = 240
SHEET_COLS = 8
SHEET_ROWS = 25

# Vision model for filter and crop, through Ollama. The address can be set
# for one run with the OLLAMA_HOST environment variable, for an Ollama on
# another machine.
MODEL = "qwen3.8-27b-64k:latest"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# filter: one yes/no question per kind of mark. An image is kept on "yes".
QUESTIONS = {
    "signature": (
        "Does this image show one handwritten signature by itself, written in the Latin alphabet, on a plain or "
        "paper background? Answer no if the signature is in any other script (for example Cyrillic, Greek, Arabic, "
        "Hebrew, Georgian, Devanagari, Chinese, Japanese, or Korean). Answer no if it is a photograph of a person "
        "or object, a whole letter or document, a list of several signatures, a banknote, a signature with "
        "drawings or printed text beside it, or anything else. Answer with one word: yes or no."
    ),
    "on-paper": (
        "Look at the surface behind this signature. Is the signature written on paper, or shown on a plain blank "
        "background? Answer no only if it is painted or written on a painting or other artwork, where canvas "
        "weave, brushwork, or a painted coloured surface is visible behind it. Answer with one word: yes or no."
    ),
    "seal": (
        "Does this image show a single round official seal by itself, filling most of the image? "
        "Answer no if it is an envelope, a certificate, a whole document, or anything else. "
        "Answer with one word: yes or no."
    ),
    "letterhead": (
        "Does this image show a letter or sheet of paper with a printed letterhead at the top, or a printed "
        "letterhead by itself? Answer with one word: yes or no."
    ),
}

# crop: the model gives the point where the printed letterhead ends, as a
# percentage of the image height. CROP_MARGIN is added below it; answers of 0
# (no letterhead) or above CROP_MAX are logged and the image is left out.
CROP_QUESTION = (
    "This is a scan of a letter or business document. The letterhead is the printed heading at the top: a name, "
    "emblem, picture, or address printed before the date and the body of the letter begin. At what percentage of "
    "the image height, measured from the top edge, does the printed letterhead end? Answer with a whole number "
    "from 1 to 100 and nothing else. If there is no printed letterhead, or the image is not a letter, answer 0."
)
# Answers from CROP_WHOLE upward mean the image is already nothing but a
# letterhead, and it is kept whole.
CROP_MARGIN = 3
CROP_MAX = 60
CROP_WHOLE = 80

# Images are scaled down to this many pixels on their longest side before
# they are shown to the model, which is much faster and loses nothing it needs.
MODEL_SIDE = 1024

# export: one entry per kind of mark. "source" is the folder under commons/
# the images are taken from; "trigger" is the word the prompt uses later;
# "caption" is the sentence written for each image, with {colour} and {ground}
# filled in from the image itself. The ground is normally read from the
# image's border; "ground": "whole" reads it from the whole image instead, for
# scans of paper that may have a dark surround at the edges.
KINDS = {
    "seals": {
        "source": "seals",
        "trigger": "sglmk",
        "caption": "a round embossed paper seal in {colour} with a scalloped edge and a ring of lettering around an emblem, on a {ground} background, {trigger}",
    },
    "signatures": {
        "source": "signatures",
        "trigger": "sgntr",
        "caption": "a handwritten signature in {colour} ink on a {ground} background, {trigger}",
    },
    "letterheads": {
        "source": "letterheads/cropped",
        "trigger": "lthd",
        "ground": "whole",
        "caption": "a printed letterhead at the top of a sheet of {ground} paper, {trigger}",
    },
}

# export: images are reduced so their longest side is at most EXPORT_MAX and
# enlarged so it is at least EXPORT_MIN. An image more than MAX_ASPECT times
# as wide as it is tall (or the reverse) gets more of its own ground added
# along the long edges until it is within that proportion.
EXPORT_MAX = 1024
EXPORT_MIN = 512
MAX_ASPECT = 3.0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff"}

PAUSE = 0.5          # seconds between requests
TYPES = {"image/jpeg", "image/png", "image/svg+xml", "image/tiff", "image/gif", "image/webp"}

HERE = Path(__file__).resolve().parent

D = {
    "commons": HERE / "commons",      # what was downloaded, one folder per set, with its manifest
    "datasets": HERE / "datasets",    # training sets
    "lora": HERE / "lora",            # trained weights, copied back from the GPU node
    "out": HERE / "out",              # logs and contact sheets
}
ROOT = D["commons"]
DATASETS = D["datasets"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, 5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            print(f"    attempt {attempt} failed: {e}; retrying in {15 * attempt}s", flush=True)
            time.sleep(15 * attempt)
    return b""


def api(**params) -> dict:
    params |= {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5"}
    time.sleep(PAUSE)
    return json.loads(get(API + "?" + urllib.parse.urlencode(params)))


def pages(**params):
    """Yield result pages of a query, following 'continue'."""
    cont: dict = {}
    while True:
        data = api(**params, **cont)
        if "error" in data:
            die(f"API: {data['error'].get('info', data['error'])}")
        yield data.get("query", {})
        if "continue" not in data:
            return
        cont = data["continue"]


def subcategories(cat: str, depth: int, seen: set[str]) -> None:
    """Collect cat and its subcategories down to depth into seen."""
    if cat in seen:
        return
    seen.add(cat)
    if depth <= 0:
        return
    for q in pages(list="categorymembers", cmtitle=cat, cmtype="subcat", cmlimit="500"):
        for m in q.get("categorymembers", []):
            subcategories(m["title"], depth - 1, seen)


def category_info(cat: str) -> dict:
    """Commons' own counts for a category: files, subcats. Empty if it does not exist."""
    data = api(prop="categoryinfo", titles=cat)
    pgs = data.get("query", {}).get("pages", [])
    return pgs[0].get("categoryinfo", {}) if pgs else {}


def tree(cat: str) -> None:
    """Print the subcategories one level below cat with their file counts, largest first."""
    rows = []
    for q in pages(generator="categorymembers", gcmtitle=cat, gcmtype="subcat", gcmlimit="500", prop="categoryinfo"):
        for p in q.get("pages", []):
            ci = p.get("categoryinfo", {})
            rows.append((ci.get("files", 0), ci.get("subcats", 0), p["title"]))
    print(f"{'files':>8s} {'subcats':>8s}  subcategory")
    for f, s, title in sorted(rows, reverse=True):
        print(f"{f:8d} {s:8d}  {title}")


def files(cat: str):
    """Yield (title, page id, imageinfo) for every file directly in cat."""
    for q in pages(
        generator="categorymembers", gcmtitle=cat, gcmtype="file", gcmlimit="50",
        prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=str(WIDTH),
    ):
        for p in q.get("pages", []):
            if p.get("imageinfo"):
                yield p["title"], p.get("pageid", 0), p["imageinfo"][0]


def meta(info: dict, key: str) -> str:
    v = info.get("extmetadata", {}).get(key, {}).get("value", "")
    return re.sub(r"<[^>]+>", "", str(v)).strip()


def safe_name(title: str, url: str, pageid: int) -> str:
    """Shortened title plus the Commons page id, so long titles that differ only at the end stay distinct."""
    stem = re.sub(r"[^\w.\- ]", "_", title.removeprefix("File:")).strip()
    stem = stem.rsplit(".", 1)[0][:60].rstrip("_ ")
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
    return f"{stem.replace(' ', '_')}_{pageid}{ext}"


def images(dest: Path) -> list[Path]:
    return sorted(p for p in dest.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def ask(image: Path, question: str) -> str:
    """One question about one image, to the local vision model. Returns its answer, lower-cased."""
    import io

    import ollama
    from PIL import Image

    im = Image.open(image).convert("RGBA")
    im.thumbnail((MODEL_SIDE, MODEL_SIDE))
    flat = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    buf = io.BytesIO()
    flat.save(buf, "PNG")
    r = ollama.Client(host=OLLAMA_HOST).chat(
        model=MODEL,
        messages=[{"role": "user", "content": question, "images": [buf.getvalue()]}],
        think=False,
        keep_alive=-1,
        options={"temperature": 0, "num_ctx": 8192},
    )
    return (r.message.content or "").strip().lower()


def set_name(dest: Path) -> str:
    """A folder under commons/ as it is named on the command line, e.g. signatures or letterheads/cropped."""
    return dest.relative_to(ROOT).as_posix()


def done_in(name: str, **match: str) -> set[str]:
    """Files already recorded in out/NAME_log.csv on rows whose columns match."""
    log = D["out"] / f"{name}_log.csv"
    if not log.exists():
        return set()
    with log.open(encoding="utf-8", newline="") as f:
        return {row["file"] for row in csv.DictReader(f) if all(row.get(k) == v for k, v in match.items())}


def log_row(name: str, header: list[str], row: list) -> None:
    p = D["out"] / f"{name}_log.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


FILTER_HEADER = ["set", "kind", "file", "answer", "kept", "seconds"]
CROP_HEADER = ["set", "file", "answer", "percent", "cropped", "seconds"]
EXPORT_HEADER = ["dataset", "file", "width", "height", "scale", "colour", "ground", "caption"]


def tidy() -> None:
    """Move logs and contact sheets left beside the images by earlier versions of this script into out/."""
    def rows(path: Path) -> list[dict]:
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    moved = 0
    for d in [ROOT, *sorted(x for x in ROOT.rglob("*") if x.is_dir())] if ROOT.is_dir() else []:
        if d.name == "sheets" and d != ROOT:
            name = set_name(d.parent).replace("/", "_")
            (D["out"] / "sheets").mkdir(parents=True, exist_ok=True)
            for s in sorted(d.glob("sheet_*.png")):
                s.rename(D["out"] / "sheets" / f"{name}_{s.stem.removeprefix('sheet_')}.png")
                moved += 1
            if not any(d.iterdir()):
                d.rmdir()
            continue
        for log in sorted(d.glob("filter*_log.csv")):
            kind = log.stem.removeprefix("filter_").removesuffix("_log").removesuffix("log").rstrip("_") or "signature"
            for r in rows(log):
                log_row("filter", FILTER_HEADER, [set_name(d), kind, r["file"], r["answer"], r["kept"], r["seconds"]])
            log.unlink()
            moved += 1
        log = d / "crop_log.csv"
        if log.exists():
            for r in rows(log):
                log_row("crop", CROP_HEADER, [set_name(d), r["file"], r["answer"], r["percent"], r["cropped"], r["seconds"]])
            log.unlink()
            moved += 1
    for log in sorted(DATASETS.glob("*_export_log.csv")) if DATASETS.is_dir() else []:
        for r in rows(log):
            log_row("export", EXPORT_HEADER, [log.stem.removesuffix("_export_log"), *(r[k] for k in EXPORT_HEADER[1:])])
        log.unlink()
        moved += 1
    if moved:
        print(f"moved {moved} logs and contact sheets from earlier runs into out/")


def filter_images(dest: Path, kind: str) -> None:
    """Ask QUESTIONS[kind] of every image in dest; move those not answered 'yes' to dest/rejected/."""
    seen = done_in("filter", set=set_name(dest), kind=kind)
    todo = [p for p in images(dest) if p.name not in seen]
    print(f"filter ({kind}): {len(todo)} images to check with {MODEL}")
    rejected = dest / "rejected"
    n_rej = 0
    for i, p in enumerate(todo, 1):
        t0 = time.time()
        answer = ask(p, QUESTIONS[kind])
        keep = answer.strip().lower().startswith("yes")
        if not keep:
            rejected.mkdir(exist_ok=True)
            p.rename(rejected / p.name)
            n_rej += 1
        log_row("filter", FILTER_HEADER, [set_name(dest), kind, p.name, answer[:40], int(keep), f"{time.time() - t0:.1f}"])
        print(f"  [{i}/{len(todo)}] {'keep  ' if keep else 'REJECT'} {p.name}  {time.time() - t0:.1f}s", flush=True)
    print(f"filter complete: {n_rej} moved to {rejected.relative_to(HERE)}/, {len(todo) - n_rej} kept (answers in out/filter_log.csv)")


def crop_letterheads(dest: Path) -> None:
    """Cut the printed letterhead from the top of every image in dest, into dest/cropped/."""
    from PIL import Image

    seen = done_in("crop", set=set_name(dest))
    out_dir = dest / "cropped"
    out_dir.mkdir(exist_ok=True)
    n = 0
    todo = [p for p in images(dest) if p.name not in seen]
    print(f"crop: {len(todo)} images to do with {MODEL}")
    for i, p in enumerate(todo, 1):
        t0 = time.time()
        answer = ask(p, CROP_QUESTION)
        m = re.search(r"\d+", answer)
        pct = int(m.group()) if m else 0
        whole = pct >= CROP_WHOLE
        ok = whole or 0 < pct <= CROP_MAX
        if ok:
            im = Image.open(p).convert("RGB")
            bottom = im.height if whole else min(im.height, round(im.height * (pct + CROP_MARGIN) / 100))
            im.crop((0, 0, im.width, bottom)).save(out_dir / (p.stem + ".png"))
            n += 1
        log_row("crop", CROP_HEADER, [set_name(dest), p.name, answer[:40], pct, int(ok), f"{time.time() - t0:.1f}"])
        note = "all letterhead, kept whole" if whole else f"top {pct}%" if ok else ("no letterhead" if pct == 0 else f"{pct}% is unclear, left out")
        print(f"  [{i}/{len(todo)}] {note:32s} {p.name}  {time.time() - t0:.1f}s", flush=True)
    print(f"crop complete: {n} letterheads in {out_dir.relative_to(HERE)}/ (answers in out/crop_log.csv)")


def colour_name(rgb) -> str:
    """A plain word for a colour, for captions. Approximate by design."""
    import colorsys

    r, g, b = (float(x) for x in rgb)
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    h, v = h * 360, v * 255
    if v < 60:
        return "black"
    if s < 0.12:
        return "white" if v > 215 else "grey" if v > 95 else "black"
    if s < 0.30 and v > 185:
        return "cream" if 15 <= h < 80 else "pale green" if h < 170 else "pale blue" if h < 265 else "pale pink"
    if h < 15 or h >= 340:
        return "red" if v > 110 else "dark red"
    if h < 45:
        return "orange" if v > 175 and s > 0.5 else "brown"
    if h < 70:
        return "yellow" if v > 150 else "olive"
    if h < 170:
        return "green"
    if h < 200:
        return "blue-green"
    if h < 265:
        return "blue"
    if h < 300:
        return "purple"
    return "pink" if v > 150 else "purple"


def ground_and_mark(im, whole: bool = False) -> tuple[tuple, tuple]:
    """The colour of an image's ground (from its border, or from the whole image) and of the mark on it."""
    import numpy as np

    a = np.asarray(im.convert("RGB"), dtype=np.int16)
    h, w = a.shape[:2]
    m = max(2, min(h, w) // 20)
    border = np.concatenate([a[:m].reshape(-1, 3), a[-m:].reshape(-1, 3), a[:, :m].reshape(-1, 3), a[:, -m:].reshape(-1, 3)])
    ground = np.median(a.reshape(-1, 3) if whole else border, axis=0)
    diff = np.abs(a - ground).sum(axis=2)
    marked = a[diff > 90]
    if len(marked) < 50:
        return tuple(ground), (0, 0, 0)
    # of the pixels that differ from the ground, take the most strongly coloured third
    # (a seal's field and not its pale rim)
    sat = (marked.max(axis=1) - marked.min(axis=1)) / np.maximum(marked.max(axis=1), 1)
    sat[marked.max(axis=1) < 60] = 0                       # near-black pixels have no colour worth counting
    if np.median(sat) < 0.12:                              # a mark with no colour (black or grey ink): take its core,
        far = np.abs(marked - ground).sum(axis=1)          # the third of its pixels furthest from the ground
        pick = marked[far >= np.quantile(far, 0.67)]
    else:
        pick = marked[sat >= np.quantile(sat, 0.67)]
    return tuple(ground), tuple(np.median(pick, axis=0))


def fit(im, ground):
    """Bring an image within the size and proportion limits, adding ground where it is too elongated."""
    from PIL import Image

    w, h = im.size
    fill = tuple(int(x) for x in ground)
    if w > MAX_ASPECT * h:
        new_h = round(w / MAX_ASPECT)
        canvas = Image.new("RGB", (w, new_h), fill)
        canvas.paste(im, (0, (new_h - h) // 2))
        im = canvas
    elif h > MAX_ASPECT * w:
        new_w = round(h / MAX_ASPECT)
        canvas = Image.new("RGB", (new_w, h), fill)
        canvas.paste(im, ((new_w - w) // 2, 0))
        im = canvas
    w, h = im.size
    long = max(w, h)
    scale = EXPORT_MAX / long if long > EXPORT_MAX else EXPORT_MIN / long if long < EXPORT_MIN else 1.0
    if scale != 1.0:
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return im, scale


def export(kind: str, name: str, force: bool) -> None:
    """Write the training set for one kind of mark: an image and a caption file per mark."""
    from PIL import Image

    spec = KINDS[kind]
    src = ROOT / spec["source"]
    if not src.is_dir():
        die(f"commons/{spec['source']} does not exist")
    dest = DATASETS / name
    dest.mkdir(parents=True, exist_ok=True)
    todo = images(src)
    print(f"export ({kind}): {len(todo)} images from commons/{spec['source']}/")
    written = skipped = enlarged = reduced = padded = 0
    colours: dict[str, int] = {}
    grounds: dict[str, int] = {}
    for p in todo:
        out = dest / (p.stem + ".png")
        if out.exists() and not force:
            skipped += 1
            continue
        try:
            im = Image.open(p).convert("RGBA")
        except Exception as e:  # noqa: BLE001
            print(f"  could not read {p.name}: {e}")
            continue
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
        ground, mark = ground_and_mark(im, whole=spec.get("ground") == "whole")
        before = im.size
        im, scale = fit(im, ground)
        padded += abs(before[0] / before[1] - im.size[0] / im.size[1]) > 0.01
        enlarged += scale > 1
        reduced += scale < 1
        c, g = colour_name(mark), colour_name(ground)
        colours[c] = colours.get(c, 0) + 1
        grounds[g] = grounds.get(g, 0) + 1
        im.save(out)
        caption = spec["caption"].format(colour=c, ground=g, trigger=spec["trigger"])
        (dest / (p.stem + ".txt")).write_text(caption + "\n", encoding="utf-8")
        log_row("export", EXPORT_HEADER, [name, out.name, im.width, im.height, f"{scale:.2f}", c, g, caption])
        written += 1
    print(f"  {written} written, {skipped} already present, in datasets/{name}/ (captions also in out/export_log.csv)")
    print(f"  {reduced} reduced, {enlarged} enlarged, {padded} given extra ground")
    if "{colour}" in spec["caption"]:
        print("  colour of the mark: " + ", ".join(f"{k} {v}" for k, v in sorted(colours.items(), key=lambda kv: -kv[1])))
    print("  ground:             " + ", ".join(f"{k} {v}" for k, v in sorted(grounds.items(), key=lambda kv: -kv[1])))
    print(f"  example caption:    {spec['caption'].format(colour='blue', ground='white', trigger=spec['trigger'])}")


def make_sheets(dest: Path) -> None:
    """Contact sheets of everything in dest, SHEET_COLS x SHEET_ROWS per sheet, labelled by file name."""
    from PIL import Image, ImageDraw

    imgs = images(dest)
    if not imgs:
        die(f"no images in {dest}")
    sheets = D["out"] / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    name = set_name(dest).replace("/", "_")
    for old in sheets.glob(f"{name}_[0-9][0-9].png"):      # a set that has shrunk leaves no stale sheets behind
        old.unlink()
    per, cell = SHEET_COLS * SHEET_ROWS, SHEET_THUMB
    for s in range(0, len(imgs), per):
        batch = imgs[s : s + per]
        rows = -(-len(batch) // SHEET_COLS)
        sheet = Image.new("RGB", (SHEET_COLS * cell, rows * (cell + 16)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, p in enumerate(batch):
            x, y = (k % SHEET_COLS) * cell, (k // SHEET_COLS) * (cell + 16)
            try:
                im = Image.open(p).convert("RGBA")
                im.thumbnail((cell - 8, cell - 8))
                bg = Image.new("RGBA", im.size, "white")
                sheet.paste(Image.alpha_composite(bg, im).convert("RGB"), (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
            except Exception:  # noqa: BLE001
                draw.text((x + 4, y + 4), "unreadable", fill="red")
            draw.text((x + 4, y + cell), p.stem[:36], fill="black")
        out = sheets / f"{name}_{s // per + 1:02d}.png"
        sheet.save(out)
        print(f"wrote {out.relative_to(HERE)} ({len(batch)} images)")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def category(args) -> str:
    """The category named on the command line, checked against Commons."""
    cat = args.category if args.category.startswith("Category:") else "Category:" + args.category
    ci = category_info(cat)
    if not ci:
        die(f"{cat} does not exist on Commons, or is empty. Check the name on commons.wikimedia.org.")
    print(f"{cat}: {ci.get('files', 0)} files directly in it, {ci.get('subcats', 0)} subcategories")
    return cat


def folder(args) -> Path:
    dest = ROOT / args.name
    if not dest.is_dir():
        die(f"commons/{args.name} does not exist")
    return dest


def stage_tree(args) -> None:
    tree(category(args))


def stage_list(args) -> None:
    walk(args, list_only=True)


def stage_download(args) -> None:
    walk(args, list_only=False)


def stage_filter(args) -> None:
    filter_images(folder(args), args.kind)


def stage_crop(args) -> None:
    crop_letterheads(folder(args))


def stage_sheet(args) -> None:
    make_sheets(folder(args))


def stage_export(args) -> None:
    export(args.kind, args.name or args.kind, args.force)


def walk(args, list_only: bool) -> None:
    """Go through a category's files: count them (list) or fetch the usable ones (download)."""
    cat = category(args)
    accept = re.compile(LICENCES[args.licences])

    print(f"collecting subcategories of {cat} to depth {args.depth} ...", flush=True)
    cats: set[str] = set()
    subcategories(cat, args.depth, cats)
    print(f"{len(cats)} categories")

    dest = ROOT / (args.name or re.sub(r"\W+", "_", cat.removeprefix("Category:")).lower())
    header = ["file", "title", "page", "licence", "licence_name", "author", "credit", "attribution_required", "width", "height"]
    counts: dict[str, int] = {}
    seen: set[str] = set()
    kept = skipped = small = usable = 0
    kept_f = skip_f = None
    if not list_only:
        dest.mkdir(parents=True, exist_ok=True)
        new = not (dest / "manifest.csv").exists()
        kept_f = (dest / "manifest.csv").open("a", newline="", encoding="utf-8")
        skip_f = (dest / "skipped.csv").open("a", newline="", encoding="utf-8")
        kept_w, skip_w = csv.writer(kept_f), csv.writer(skip_f)
        if new:
            kept_w.writerow(header)
            skip_w.writerow(["title", "page", "licence", "reason"])

    for i, c in enumerate(sorted(cats), 1):
        if i > 1:
            print(f"[{i - 1}/{len(cats)}] {prev}: {prev_n} files", flush=True)
        prev, prev_n = c, 0
        for title, pageid, info in files(c):
            prev_n += 1
            if len(seen) and len(seen) % 100 == 0 and title not in seen:
                print(f"  ... {len(seen)} files examined, {kept} kept, {skipped} skipped", flush=True)
            if title in seen:
                continue
            seen.add(title)
            lic = meta(info, "License").lower() or "unknown"
            counts[lic] = counts.get(lic, 0) + 1
            too_small = info.get("mime") != "image/svg+xml" and max(info.get("width") or 0, info.get("height") or 0) < args.min_size
            small += too_small
            if list_only:
                continue
            page = info.get("descriptionurl", "")
            if info.get("mime") not in TYPES:
                skip_w.writerow([title, page, lic, f"type {info.get('mime')}"])
                skipped += 1
                continue
            if not accept.match(lic):
                skip_w.writerow([title, page, lic, "licence not accepted"])
                skipped += 1
                continue
            if too_small:
                skip_w.writerow([title, page, lic, f"too small ({info.get('width')}x{info.get('height')})"])
                skipped += 1
                continue
            usable += 1
            if (usable - 1) % args.every:
                continue
            url = info.get("thumburl") or info["url"]
            out = dest / safe_name(title, url, pageid)
            t0 = time.time()
            fresh = not out.exists()
            if fresh:
                time.sleep(PAUSE)
                out.write_bytes(get(url))
                kept_w.writerow([
                    out.name, title, page, lic, meta(info, "LicenseShortName"), meta(info, "Artist"),
                    meta(info, "Credit"), meta(info, "AttributionRequired"),
                    info.get("thumbwidth") or info.get("width"), info.get("thumbheight") or info.get("height"),
                ])
                kept_f.flush()
            kept += 1
            how = f"{time.time() - t0:4.1f}s" if fresh else "already present"
            print(f"  [{kept}{'/' + str(args.limit) if args.limit else ''}] {out.name}  {how}  ({skipped} skipped so far)", flush=True)
            if args.limit and kept >= args.limit:
                break
        if args.limit and kept >= args.limit:
            break

    if cats:
        print(f"[{len(cats)}/{len(cats)}] {prev}: {prev_n} files", flush=True)
    print("\nfiles by licence:")
    for lic, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        mark = "keep" if accept.match(lic) else "skip"
        print(f"  {n:6d}  {lic:20s} {mark}")
    print(f"\n{small} of {len(seen)} files are under {args.min_size} px on their longest side")
    if not list_only:
        print(f"\n{kept} files in {dest.relative_to(HERE)}/, {skipped} skipped (see skipped.csv there)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True, metavar="stage")

    def walking(p) -> None:
        p.add_argument("category", help='e.g. "Category:PD signature"')
        p.add_argument("--depth", type=int, default=0, help="how many levels of subcategory to include (default 0)")
        p.add_argument("--licences", choices=list(LICENCES), default="pd", help="which licences to keep (default pd)")
        p.add_argument("--min-size", type=int, default=MIN_SIDE, help=f"skip images whose longest side is under this (default {MIN_SIDE})")

    p = sub.add_parser("tree", help="show a category's subcategories with their file counts")
    p.add_argument("category", help='e.g. "Category:Sealing stamps"')
    p.set_defaults(run=stage_tree)

    p = sub.add_parser("list", help="count a category's files by licence and size; download nothing")
    walking(p)
    p.set_defaults(run=stage_list, name=None, limit=None, every=1)

    p = sub.add_parser("download", help="download a category's freely usable images into commons/NAME/")
    walking(p)
    p.add_argument("--name", help="folder name under commons/ (default: from the category)")
    p.add_argument("--limit", type=int, help="stop after this many files kept")
    p.add_argument("--every", type=int, default=1, help="keep only every Nth usable file, to spread a sample across a large category")
    p.set_defaults(run=stage_download)

    p = sub.add_parser("filter", help="check every image in commons/NAME with the vision model; move failures to rejected/")
    p.add_argument("kind", choices=list(QUESTIONS), help="which question to ask")
    p.add_argument("--name", required=True, help="folder under commons/")
    p.set_defaults(run=stage_filter)

    p = sub.add_parser("crop", help="cut the letterhead from every image in commons/NAME into cropped/")
    p.add_argument("--name", required=True, help="folder under commons/")
    p.set_defaults(run=stage_crop)

    p = sub.add_parser("sheet", help="make contact sheets of commons/NAME")
    p.add_argument("--name", required=True, help="folder under commons/, e.g. signatures or letterheads/cropped")
    p.set_defaults(run=stage_sheet)

    p = sub.add_parser("export", help="make the training set for one kind of mark in datasets/")
    p.add_argument("kind", choices=list(KINDS), help="which kind of mark")
    p.add_argument("--name", help="dataset folder name under datasets/ (default: the kind)")
    p.add_argument("--force", action="store_true", help="redo images even if already exported")
    p.set_defaults(run=stage_export)

    args = ap.parse_args()
    for d in D.values():
        d.mkdir(exist_ok=True)
    tidy()
    args.run(args)


if __name__ == "__main__":
    main()
