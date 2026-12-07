#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["Pillow>=10", "ollama>=0.4"]
# ///
"""
attestation.py — gather marks of attestation (seals, signatures, letterheads) from Wikimedia Commons.

Stages (download, filter and crop are resumable and skip what is already done):

  tree      show a category's subcategories and how many files each holds
  list      count a category's files by licence and size; download nothing
  download  Commons category  ->  freely usable images              commons/NAME/
  filter    a local vision model sets aside what fails a question   commons/NAME/rejected/
  crop      a local vision model cuts the letterhead from each letter  commons/NAME/cropped/
  sheet     contact sheets of a folder                              commons/NAME/sheets/

  uv run attestation.py tree "Category:Sealing stamps"
  uv run attestation.py list "Category:PD signature"
  uv run attestation.py download "Category:Embossed sealing stamps" --name seals --every 70 --min-size 150
  uv run attestation.py download "Category:PD signature" --name signatures --every 10
  uv run attestation.py filter signature --name signatures
  uv run attestation.py filter on-paper --name signatures
  uv run attestation.py download "Category:Letterheads" --name letterheads
  uv run attestation.py crop --name letterheads
  uv run attestation.py sheet --name letterheads/cropped

download writes commons/NAME/manifest.csv, recording for every file kept its
Commons page, licence, and author. Files whose licence is not accepted, or
which are too small, are listed in commons/NAME/skipped.csv and not downloaded.

filter and crop use a vision model through Ollama, on this machine unless the
OLLAMA_HOST environment variable names another. filter moves images that fail
the question for their kind into commons/NAME/rejected/ (nothing is deleted).
crop writes the top of each letter, down to where the model says the printed
letterhead ends, into commons/NAME/cropped/.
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

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff"}

PAUSE = 0.5          # seconds between requests
TYPES = {"image/jpeg", "image/png", "image/svg+xml", "image/tiff", "image/gif", "image/webp"}

ROOT = Path(__file__).resolve().parent / "commons"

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


def done_in(log: Path) -> set[str]:
    if not log.exists():
        return set()
    with log.open(encoding="utf-8", newline="") as f:
        return {row["file"] for row in csv.DictReader(f)}


def log_to(log: Path, header: list[str], row: list) -> None:
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def filter_images(dest: Path, kind: str) -> None:
    """Ask QUESTIONS[kind] of every image in dest; move those not answered 'yes' to dest/rejected/."""
    log = dest / f"filter_{kind}_log.csv"
    seen = done_in(log)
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
        log_to(log, ["file", "answer", "kept", "seconds"], [p.name, answer[:40], int(keep), f"{time.time() - t0:.1f}"])
        print(f"  [{i}/{len(todo)}] {'keep  ' if keep else 'REJECT'} {p.name}  {time.time() - t0:.1f}s", flush=True)
    print(f"filter complete: {n_rej} moved to {rejected.relative_to(ROOT.parent)}/, {len(todo) - n_rej} kept")


def crop_letterheads(dest: Path) -> None:
    """Cut the printed letterhead from the top of every image in dest, into dest/cropped/."""
    from PIL import Image

    log = dest / "crop_log.csv"
    seen = done_in(log)
    out_dir = dest / "cropped"
    out_dir.mkdir(exist_ok=True)
    n = 0
    # Images an earlier run left out although the model said they were all letterhead: keep them whole.
    if log.exists():
        with log.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                src, out = dest / row["file"], out_dir / (Path(row["file"]).stem + ".png")
                if row["cropped"] == "0" and int(row["percent"] or 0) >= CROP_WHOLE and src.exists() and not out.exists():
                    Image.open(src).convert("RGB").save(out)
                    n += 1
                    print(f"  kept whole (from the log)        {row['file']}")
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
        log_to(log, ["file", "answer", "percent", "cropped", "seconds"], [p.name, answer[:40], pct, int(ok), f"{time.time() - t0:.1f}"])
        note = "all letterhead, kept whole" if whole else f"top {pct}%" if ok else ("no letterhead" if pct == 0 else f"{pct}% is unclear, left out")
        print(f"  [{i}/{len(todo)}] {note:32s} {p.name}  {time.time() - t0:.1f}s", flush=True)
    print(f"crop complete: {n} letterheads in {out_dir.relative_to(ROOT.parent)}/")


def make_sheets(dest: Path) -> None:
    """Contact sheets of everything in dest, SHEET_COLS x SHEET_ROWS per sheet, labelled by file name."""
    from PIL import Image, ImageDraw

    imgs = images(dest)
    if not imgs:
        die(f"no images in {dest}")
    sheets = dest / "sheets"
    sheets.mkdir(exist_ok=True)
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
        out = sheets / f"sheet_{s // per + 1:02d}.png"
        sheet.save(out)
        print(f"wrote {out.relative_to(ROOT.parent)} ({len(batch)} images)")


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
        print(f"\n{kept} files in {dest.relative_to(ROOT.parent)}/, {skipped} skipped (see skipped.csv)")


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

    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
