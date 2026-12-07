#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["Pillow>=10"]
# ///
"""
commons.py — download the files of a Wikimedia Commons category, keeping only freely usable ones.

  uv run commons.py "Category:Signatures" --name signatures --depth 2
  uv run commons.py "Category:Siegelmarken" --name seals --limit 500
  uv run commons.py "Category:Signatures" --list --depth 1      (count only, download nothing)
  uv run commons.py --sheet --name signatures                   (contact sheets of what was downloaded)

Files go to commons/NAME/, with commons/NAME/manifest.csv recording, for every
file kept, its Commons page, licence, and author. Files whose licence is not
accepted, or which are too small, are listed in commons/NAME/skipped.csv and
not downloaded. Resumable: files already present are skipped.
"""

import argparse
import csv
import json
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

# Wikimedia asks every script to identify itself with a contact address.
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


def files(cat: str):
    """Yield (title, imageinfo) for every file directly in cat."""
    for q in pages(
        generator="categorymembers", gcmtitle=cat, gcmtype="file", gcmlimit="50",
        prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=str(WIDTH),
    ):
        for p in q.get("pages", []):
            if p.get("imageinfo"):
                yield p["title"], p["imageinfo"][0]


def meta(info: dict, key: str) -> str:
    v = info.get("extmetadata", {}).get(key, {}).get("value", "")
    return re.sub(r"<[^>]+>", "", str(v)).strip()


def safe_name(title: str, url: str) -> str:
    stem = re.sub(r"[^\w.\- ]", "_", title.removeprefix("File:")).strip()
    stem = stem.rsplit(".", 1)[0][:120]
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
    return stem.replace(" ", "_") + ext


def make_sheets(dest: Path) -> None:
    """Contact sheets of everything in dest, SHEET_COLS x SHEET_ROWS per sheet, labelled by file name."""
    from PIL import Image, ImageDraw

    imgs = sorted(p for p in dest.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff"})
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
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("category", nargs="?", help='e.g. "Category:Signatures"')
    ap.add_argument("--name", help="folder name under commons/ (default: from the category)")
    ap.add_argument("--depth", type=int, default=0, help="how many levels of subcategory to include (default 0)")
    ap.add_argument("--licences", choices=list(LICENCES), default="pd", help="which licences to keep (default pd)")
    ap.add_argument("--limit", type=int, help="stop after this many files kept")
    ap.add_argument("--min-size", type=int, default=MIN_SIDE, help=f"skip images whose longest side is under this (default {MIN_SIDE})")
    ap.add_argument("--list", action="store_true", help="count files per licence and size and stop; download nothing")
    ap.add_argument("--sheet", action="store_true", help="make contact sheets of commons/NAME and stop (needs --name)")
    args = ap.parse_args()

    if args.sheet:
        if not args.name:
            die("--sheet needs --name")
        make_sheets(ROOT / args.name)
        return
    if not args.category:
        die("give a category, e.g. \"Category:Signatures\"")

    if "CONTACT_EMAIL" in USER_AGENT:
        die("set a contact address in USER_AGENT at the top of the script (Wikimedia requires one)")
    cat = args.category if args.category.startswith("Category:") else "Category:" + args.category
    accept = re.compile(LICENCES[args.licences])

    print(f"collecting subcategories of {cat} to depth {args.depth} ...", flush=True)
    cats: set[str] = set()
    subcategories(cat, args.depth, cats)
    print(f"{len(cats)} categories")

    dest = ROOT / (args.name or re.sub(r"\W+", "_", cat.removeprefix("Category:")).lower())
    header = ["file", "title", "page", "licence", "licence_name", "author", "credit", "attribution_required", "width", "height"]
    counts: dict[str, int] = {}
    seen: set[str] = set()
    kept = skipped = small = 0
    kept_f = skip_f = None
    if not args.list:
        dest.mkdir(parents=True, exist_ok=True)
        new = not (dest / "manifest.csv").exists()
        kept_f = (dest / "manifest.csv").open("a", newline="", encoding="utf-8")
        skip_f = (dest / "skipped.csv").open("a", newline="", encoding="utf-8")
        kept_w, skip_w = csv.writer(kept_f), csv.writer(skip_f)
        if new:
            kept_w.writerow(header)
            skip_w.writerow(["title", "page", "licence", "reason"])

    for c in sorted(cats):
        for title, info in files(c):
            if title in seen:
                continue
            seen.add(title)
            lic = meta(info, "License").lower() or "unknown"
            counts[lic] = counts.get(lic, 0) + 1
            too_small = info.get("mime") != "image/svg+xml" and max(info.get("width") or 0, info.get("height") or 0) < args.min_size
            small += too_small
            if args.list:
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
            url = info.get("thumburl") or info["url"]
            out = dest / safe_name(title, url)
            if not out.exists():
                time.sleep(PAUSE)
                out.write_bytes(get(url))
                kept_w.writerow([
                    out.name, title, page, lic, meta(info, "LicenseShortName"), meta(info, "Artist"),
                    meta(info, "Credit"), meta(info, "AttributionRequired"),
                    info.get("thumbwidth") or info.get("width"), info.get("thumbheight") or info.get("height"),
                ])
                kept_f.flush()
            kept += 1
            if kept % 25 == 0:
                print(f"  {kept} kept, {skipped} skipped  ({c})", flush=True)
            if args.limit and kept >= args.limit:
                break
        if args.limit and kept >= args.limit:
            break

    print("\nfiles by licence:")
    for lic, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        mark = "keep" if accept.match(lic) else "skip"
        print(f"  {n:6d}  {lic:20s} {mark}")
    print(f"\n{small} of {len(seen)} files are under {args.min_size} px on their longest side")
    if not args.list:
        print(f"\n{kept} files in {dest.relative_to(ROOT.parent)}/, {skipped} skipped (see skipped.csv)")


if __name__ == "__main__":
    main()
