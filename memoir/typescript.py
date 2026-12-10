#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "Pillow>=10", "ollama>=0.4"]
# ///
"""
typescript.py — turn the scanned pages of the memoir into a diffusion training set.

Stages:

  sheet    png/  ->  contact sheets, each page labelled with its number   out/sheets/typescript_NN.png
  export   png/  ->  training set, sized and captioned                    datasets/NAME/*.png + *.txt
  status   show how many pages there are, how many are left out, and what each dataset holds

  uv run typescript.py sheet
  uv run typescript.py export --exclude 12,40-43 --limit 10
  uv run typescript.py export --exclude 12,40-43

The page images in png/ are made by `pamietnik.py prepare`. Pages to leave
out of the training set (those with photographs, for example) are named with
--exclude or in EXCLUDE below; blank pages are left out without being named.
export skips pages already in the dataset.

export uses a vision model through Ollama, on this machine unless the
OLLAMA_HOST environment variable names another. Training (a FLUX.2-dev LoRA)
is done with AI Toolkit and flux2-lora-typescript.yaml on a GPU node, not
here. The trained weights are copied back into lora/.
"""

import argparse
import csv
import io
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Configuration — change these for a different scan
# ---------------------------------------------------------------------------

# Pages left out of the training set on every run, as PDF page numbers in the
# same form as --exclude, e.g. "12,40-43,118". --exclude adds to this list.
EXCLUDE = ""

# Contact sheets: thumbnail width in pixels, columns, and rows per sheet.
SHEET_THUMB = 300
SHEET_COLS = 8
SHEET_ROWS = 5

# Export. Long side of each training image, the dataset folder written when
# --name is not given, and the caption. Each page gets one sentence: CAPTION,
# then how full the page is, then what is on it, then the trigger word. The
# sentence says what is on the page and leaves out how the page looks, so
# that the look is what the trigger word comes to stand for.
EXPORT_SIZE = 1024
DATASET = "typescript"
TRIGGER = "tpscr"
CAPTION = "a page of a typewritten manuscript"

# How full a page is, measured from the image. The paper's tone is taken as
# the median grey of the page, and a pixel counts as ink when it is darker
# than FULLNESS_INK times that tone. A strip FULLNESS_EDGE wide (as a share
# of the page) is ignored on every side, where a scan may have a dark
# surround. The rest is divided into FULLNESS_GRID cells (rows, columns); a
# cell counts as typed in when more than FULLNESS_CELL of its pixels are
# ink, and the share of such cells picks the wording from FULLNESS (upper
# limit, wording). Pages measured as blank are not exported. The share is
# printed for every page, for setting these.
FULLNESS_INK = 0.6
FULLNESS_EDGE = 0.03
FULLNESS_GRID = (16, 12)
FULLNESS_CELL = 0.004
FULLNESS = [(0.01, "blank"), (0.2, "a few lines"), (0.5, "partly filled"), (1.01, "densely filled")]

# What is on the page is listed by a local vision model through Ollama. The
# address can be set for one run with the OLLAMA_HOST environment variable,
# for an Ollama on another machine.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
CAPTION_MODEL = "qwen3.8-27b-64k:latest"
CAPTION_SYSTEM = """You are helping to caption images used to train an image model. Each image is one scanned page of a typewritten manuscript.

List what is on the page besides ordinary typed paragraphs, as one phrase of at most 25 words that begins with the word "with".

- Choose from: a heading, a page number at the top, a handwritten correction, handwritten notes in the margin, crossed-out text, typed-over text, underlining, a numbered list, an indented passage, a table, a signature, a stamp, a photograph.
- You may say where an element is, such as "at the top" or "in the left margin".
- If none of these are on the page, output exactly: none

Rules:
- Do not read, quote, transcribe, translate, or summarise any of the text, and do not mention its topic or its language.
- Mention an element only if it is on the page, never because the text refers to it.
- Do not say how full the page is, and do not describe the typeface, the ink, the paper, or the scan.
- Output only the phrase, in lower case, with no full stop."""
CAPTION_USER = "List what is on this page."

# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

D = {
    "png": ROOT / "png",
    "datasets": ROOT / "datasets",
    "lora": ROOT / "lora",
    "out": ROOT / "out",
}

LOG_HEADER = ["dataset", "page", "seconds", "typed_share", "caption"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def scanned_pages() -> dict[int, Path]:
    """PDF page number -> page image, for everything pamietnik.py prepare put in png/."""
    found: dict[int, Path] = {}
    for p in D["png"].glob("page-*.png"):
        m = re.fullmatch(r"page-(\d+)", p.stem)
        if m:
            found[int(m.group(1))] = p
    if not found:
        die("no page images in png/ — run `pamietnik.py prepare` first")
    return dict(sorted(found.items()))


def parse_pages(spec: str) -> set[int]:
    """Page numbers from a list such as "12,40-43,118"."""
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not m:
            die(f"cannot read '{part}' as a page or a range of pages (expected e.g. 12,40-43,118)")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if b < a:
            die(f"the range '{part}' runs backwards")
        pages.update(range(a, b + 1))
    return pages


def excluded(args, pages: dict[int, Path]) -> set[int]:
    """Pages named in EXCLUDE or --exclude."""
    out = parse_pages(EXCLUDE) | parse_pages(args.exclude or "")
    unknown = sorted(out - set(pages))
    if unknown:
        die(f"left out but not in png/: {page_list(unknown)} (pages run from {min(pages)} to {max(pages)})")
    return out


def page_list(pages) -> str:
    """Page numbers as a compact list, e.g. 12, 40-43, 118."""
    runs: list[list[int]] = []
    for n in sorted(pages):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def stem(n: int) -> str:
    return f"page_{n:03d}"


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


def fullness(img: Image.Image) -> tuple[float, str]:
    """Share of the page that is typed in (0 to 1), and the wording for it."""
    grey = np.asarray(img.convert("L"))
    h, w = grey.shape
    dy, dx = round(h * FULLNESS_EDGE), round(w * FULLNESS_EDGE)
    grey = grey[dy : h - dy, dx : w - dx]
    ink = grey < FULLNESS_INK * float(np.median(grey))
    h, w = ink.shape
    rows, cols = FULLNESS_GRID
    used = sum(
        ink[r * h // rows : (r + 1) * h // rows, c * w // cols : (c + 1) * w // cols].mean() > FULLNESS_CELL
        for r in range(rows)
        for c in range(cols)
    )
    share = used / (rows * cols)
    return share, next(word for limit, word in FULLNESS if share < limit)


def elements(client, img: Image.Image) -> str:
    """What is on the page besides typed paragraphs, as a phrase beginning "with", or "none"."""
    buf = io.BytesIO()
    img.save(buf, "PNG")
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            r = client.chat(
                model=CAPTION_MODEL,
                messages=[
                    {"role": "system", "content": CAPTION_SYSTEM},
                    {"role": "user", "content": CAPTION_USER, "images": [buf.getvalue()]},
                ],
                think=False,
                options={"temperature": 0.2, "num_ctx": 8192},
            )
            found = " ".join((r.message.content or "").split()).strip("\"'`").rstrip(".").lower()
            if found:
                return found
            last_err = RuntimeError("empty reply")
        except Exception as e:  # noqa: BLE001
            last_err = e
        print(f"    attempt {attempt} failed: {last_err}; retrying in {10 * attempt}s", flush=True)
        time.sleep(10 * attempt)
    die(f"no caption after 3 attempts: {last_err}")
    return ""


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_sheet(args) -> None:
    """Contact sheets of every page in png/, with the pages left out outlined in red."""
    pages = scanned_pages()
    out_pages = excluded(args, pages)
    sheets = D["out"] / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for old in sheets.glob("typescript_[0-9][0-9].png"):
        old.unlink()

    numbers = list(pages)
    first = Image.open(pages[numbers[0]])
    th_w = SHEET_THUMB
    th_h = round(first.height * th_w / first.width)
    per = SHEET_COLS * SHEET_ROWS
    for s in range(0, len(numbers), per):
        batch = numbers[s : s + per]
        rows = -(-len(batch) // SHEET_COLS)
        sheet = Image.new("RGB", (SHEET_COLS * th_w, rows * (th_h + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, n in enumerate(batch):
            x, y = (k % SHEET_COLS) * th_w, (k // SHEET_COLS) * (th_h + 20)
            im = Image.open(pages[n]).convert("RGB")
            im.thumbnail((th_w, th_h))
            sheet.paste(im, (x, y))
            left_out = n in out_pages
            if left_out:
                draw.rectangle([x, y, x + th_w - 1, y + th_h - 1], outline="red", width=6)
            draw.text((x + 4, y + th_h + 2), f"{n}" + ("  left out" if left_out else ""), fill="red" if left_out else "black")
        out = sheets / f"typescript_{s // per + 1:02d}.png"
        sheet.save(out)
        print(f"wrote {out.relative_to(ROOT)} (pages {batch[0]}-{batch[-1]})")
    if out_pages:
        print(f"outlined in red, left out of export: {page_list(out_pages)}")


def stage_export(args) -> None:
    """The training set: each page reduced to EXPORT_SIZE, with a sentence about what is on it."""
    import ollama

    pages = scanned_pages()
    out_pages = excluded(args, pages)
    name = args.name or DATASET
    dest = D["datasets"] / name
    dest.mkdir(parents=True, exist_ok=True)

    wanted = [n for n in pages if n not in out_pages]
    todo = [n for n in wanted if args.force or not (dest / f"{stem(n)}.txt").exists()]
    remaining = len(todo)
    if args.limit and args.limit < len(todo):
        todo = todo[:: len(todo) // args.limit][: args.limit]
    print(f"export: {len(pages)} pages in png/, {len(out_pages)} left out, {len(wanted) - remaining} already in datasets/{name}/")
    print(f"export: {len(todo)} pages to do")

    client = ollama.Client(host=OLLAMA_HOST)
    written = 0
    blank: list[int] = []
    photographs: list[int] = []
    wordings: dict[str, int] = {}
    t_all = time.time()
    for i, n in enumerate(todo, 1):
        t0 = time.time()
        img = resize_long_side(Image.open(pages[n]).convert("RGB"), EXPORT_SIZE)
        share, full = fullness(img)
        eta = lambda: fmt((time.time() - t_all) / i * (len(todo) - i))  # noqa: E731
        if full == "blank":
            blank.append(n)
            print(f"[{i}/{len(todo)}] page {n}  typed {share:.2f}  blank, not exported  eta {eta()}", flush=True)
            continue
        found = elements(client, img)
        text = f"{CAPTION}, {full}"
        if found != "none":
            text += ", " + (found if found.startswith("with ") else f"with {found}")
        if "photograph" in found:
            photographs.append(n)
        wordings[full] = wordings.get(full, 0) + 1

        img.save(dest / f"{stem(n)}.png")
        (dest / f"{stem(n)}.txt").write_text(f"{text}, {TRIGGER}\n", encoding="utf-8")
        written += 1
        dt = time.time() - t0
        log_row("typescript", LOG_HEADER, [name, n, f"{dt:.1f}", f"{share:.2f}", text])
        print(f"[{i}/{len(todo)}] page {n}  {dt:4.1f}s  typed {share:.2f}  eta {eta()}\n    {text}", flush=True)

    print(f"export: {written} written to datasets/{name}/ (captions also in out/typescript_log.csv)")
    if wordings:
        print("  " + ", ".join(f"{w} {wordings[w]}" for _, w in FULLNESS if w in wordings))
    if blank:
        print(f"  blank, not exported: {page_list(blank)}")
    if photographs:
        print(f"  captioned as having a photograph: {page_list(photographs)}")
        print("  to leave these out, delete their files from the dataset and name them with --exclude")
    left = remaining - len(todo)
    if left:
        print(f"  {left} pages still to do — run export again without --limit")


def stage_status(args) -> None:
    pages = scanned_pages()
    out_pages = excluded(args, pages)
    print(f"pages in png/:  {len(pages)}")
    print(f"left out:       {len(out_pages)}" + (f"  ({page_list(out_pages)})" if out_pages else ""))
    datasets = sorted(p for p in D["datasets"].glob("*") if p.is_dir())
    if not datasets:
        print("no datasets yet")
    for ds in datasets:
        images = {p.stem for p in ds.glob("*.png")}
        captions = {p.stem for p in ds.glob("*.txt")}
        line = f"dataset {ds.name}: {len(images)} images, {len(captions)} captions"
        stray = sorted(int(s.split("_")[1]) for s in images if s in {stem(n) for n in out_pages})
        if stray:
            line += f"; holds pages now left out: {page_list(stray)}"
        print(line)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sheet", "export", "status"])
    ap.add_argument("--exclude", metavar="PAGES", help="pages to leave out, e.g. 12,40-43,118 (added to EXCLUDE in the script)")
    ap.add_argument("--name", help=f"export: dataset folder to write (default: {DATASET})")
    ap.add_argument("--limit", type=int, help="export: do only this many pages, spread across the set")
    ap.add_argument("--force", action="store_true", help="export: redo pages already in the dataset")
    args = ap.parse_args()
    for d in D.values():
        d.mkdir(exist_ok=True)
    {
        "sheet": stage_sheet,
        "export": stage_export,
        "status": stage_status,
    }[args.stage](args)


if __name__ == "__main__":
    main()
