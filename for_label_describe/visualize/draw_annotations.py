#!/usr/bin/env python
"""Visualize ODVG pipeline output by drawing annotations onto images.

Two usage modes:

1. From pipeline output (reads config → results_dir):
   python -m visualize.draw_annotations -c config.yml --limit 50

2. From sampled file (reads visualize/files/{dataset}.jsonl):
   python -m visualize.draw_annotations -c config.yml --dataset train_v1
   python -m visualize.draw_annotations -c config.yml --dataset train_v2 --limit 20

Output goes to visualize/outputs/{dataset}/ in dataset mode,
or visualize/outputs/ flat in config mode.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from code.config_loader import load_config
from code.image_processor import bbox_area_ratio

# ── Paths relative to this script ──
_SCRIPT_DIR = Path(__file__).resolve().parent
_FILES_DIR = _SCRIPT_DIR / "files"
_OUTPUTS_DIR = _SCRIPT_DIR / "outputs"

# ── Color scheme ─────────────────────────────────────────────────
SUBJECT_COLOR = (220, 40, 40)
OBJECT_COLOR = (40, 120, 220)
BAR_BG = (24, 24, 28)
TEXT_WHITE = (240, 240, 245)
TEXT_SUBJECT = (255, 120, 120)
TEXT_OBJECT = (120, 180, 255)
TEXT_MUTED = (150, 150, 155)
SEPARATOR = (60, 60, 65)
BBOX_WIDTH = 3
BAR_PADDING = 16
BAR_LINE_SPACING = 6


# ── Font ──────────────────────────────────────────────────────────

def _get_font(size: int = 15) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except (OSError, IOError):
                continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.Draw, text: str, font: ImageFont.FreeTypeFont):
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


# ── Drawing ───────────────────────────────────────────────────────

def _draw_bbox(draw: ImageDraw.Draw, bbox: list[float], color: tuple):
    """Draw bbox outline centered on the bbox edge, expanding outward only."""
    x1, y1, x2, y2 = [round(v) for v in bbox]
    for i in range(BBOX_WIDTH):
        draw.rectangle(
            [x1 - i, y1 - i, x2 + i, y2 + i],
            outline=color)


def _draw_info_bar(bar_draw: ImageDraw.Draw, bar_w: int,
                   entry: dict, font_sm, font_md, font_title):
    """Render all text info onto the bar canvas. Returns bar height used."""
    subject = entry.get("subject", {})
    objects = entry.get("objects", [])
    caption = entry.get("caption", "")

    x = BAR_PADDING
    y = BAR_PADDING

    # ── Caption ──
    lines = textwrap.wrap(caption, width=90)
    for line in lines:
        if y > 2000:
            break
        bar_draw.text((x, y), line, fill=TEXT_WHITE, font=font_title)
        y += _text_size(bar_draw, line, font_title)[1] + 2
    y += BAR_LINE_SPACING

    # ── Separator ──
    bar_draw.line([(x, y), (bar_w - BAR_PADDING, y)], fill=SEPARATOR, width=1)
    y += BAR_LINE_SPACING + 2

    # ── Subject ──
    sub_phrase = subject.get("phrase", "")
    sub_pos = subject.get("global_position", "")
    sub_attrs = subject.get("attributes", {})
    sub_color = sub_attrs.get("color", "")
    sub_type = sub_attrs.get("type", sub_attrs.get("category", ""))

    sub_line = f"[Subject, RED bbox]  {sub_phrase}"
    bar_draw.text((x, y), sub_line, fill=TEXT_SUBJECT, font=font_md)
    y += _text_size(bar_draw, sub_line, font_md)[1] + 2

    sub_meta = f"           position: {sub_pos}"
    if sub_color:
        sub_meta += f"  |  color: {sub_color}"
    if sub_type:
        sub_meta += f"  |  type: {sub_type}"
    bar_draw.text((x, y), sub_meta, fill=TEXT_MUTED, font=font_sm)
    y += _text_size(bar_draw, sub_meta, font_sm)[1] + 4

    # ── Objects ──
    if objects:
        y += 2
        bar_draw.line([(x, y), (bar_w - BAR_PADDING, y)], fill=SEPARATOR, width=1)
        y += BAR_LINE_SPACING + 2

        for i, obj in enumerate(objects):
            obj_phrase = obj.get("phrase", "")
            rel = obj.get("spatial_relation", {})
            rel_dir = rel.get("relation", "")
            rel_method = rel.get("method", "")
            obj_attrs = obj.get("attributes", {})
            obj_color = obj_attrs.get("color", "")
            obj_type = obj_attrs.get("type", obj_attrs.get("category", ""))

            method_labels = {
                "rule": "(rule)",
                "lvlm": "(LVLM)",
                "lvlm_conflict": "(LVLM-conflict)",
                "lvlm_fallback_rule": "(LVLM-fallback)",
            }
            method_tag = method_labels.get(rel_method, f"({rel_method})")
            obj_line = f"[Object {i + 1}, BLUE bbox]  {obj_phrase}"
            bar_draw.text((x, y), obj_line, fill=TEXT_OBJECT, font=font_md)
            y += _text_size(bar_draw, obj_line, font_md)[1] + 2

            obj_meta = f"              relation: {rel_dir} {method_tag}"
            if obj_color:
                obj_meta += f"  |  color: {obj_color}"
            if obj_type:
                obj_meta += f"  |  type: {obj_type}"
            bar_draw.text((x, y), obj_meta, fill=TEXT_MUTED, font=font_sm)
            y += _text_size(bar_draw, obj_meta, font_sm)[1] + 4

    y += BAR_PADDING
    return y


# ── Main draw entry ───────────────────────────────────────────────

def draw_entry(entry: dict, image_path: Path, output_path: Path):
    subject = entry.get("subject", {})
    objects = entry.get("objects", [])

    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size

    draw_img = ImageDraw.Draw(img)
    sub_bbox = subject.get("bbox")
    if sub_bbox and len(sub_bbox) == 4:
        _draw_bbox(draw_img, sub_bbox, SUBJECT_COLOR)

    for obj in objects:
        obj_bbox = obj.get("bbox")
        if obj_bbox and len(obj_bbox) == 4:
            _draw_bbox(draw_img, obj_bbox, OBJECT_COLOR)

    font_sm = _get_font(13)
    font_md = _get_font(15)
    font_title = _get_font(16)

    bar_w = img_w
    temp_bar = Image.new("RGB", (bar_w, 3000), BAR_BG)
    temp_draw = ImageDraw.Draw(temp_bar)
    bar_h = _draw_info_bar(temp_draw, bar_w, entry, font_sm, font_md, font_title)

    bar = Image.new("RGB", (bar_w, bar_h), BAR_BG)
    bar_draw = ImageDraw.Draw(bar)
    _draw_info_bar(bar_draw, bar_w, entry, font_sm, font_md, font_title)

    combined = Image.new("RGB", (img_w, bar_h + img_h))
    combined.paste(bar, (0, 0))
    combined.paste(img, (0, bar_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(output_path, quality=92)


# ── Helpers ───────────────────────────────────────────────────────

def _load_entries_from_config(args) -> tuple[list[dict], Path, Path]:
    """Load entries from pipeline output (config mode)."""
    config = load_config(args.config)
    paths = config["paths"]
    image_dir = Path(paths["image_dir"])
    results_dir = Path(paths["results_dir"])
    dataset_name = Path(paths["jsonl_file"]).stem
    completed_path = results_dir / f"{dataset_name}_completed.jsonl"

    if not completed_path.exists():
        print(f"ERROR: Completed file not found: {completed_path}")
        sys.exit(1)

    with open(completed_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    output_dir = _OUTPUTS_DIR
    return entries, image_dir, output_dir


def _load_entries_from_dataset(args) -> tuple[list[dict], Path, Path]:
    """Load entries from visualize/files/{dataset}.jsonl."""
    dataset = args.dataset
    file_path = _FILES_DIR / f"{dataset}.jsonl"

    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        print(f"  Available files: {list(_FILES_DIR.glob('*.jsonl'))}")
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    # Image dir: from config if given, else default
    if args.config:
        config = load_config(args.config)
        image_dir = Path(config["paths"]["image_dir"])
    else:
        image_dir = Path("../images")

    output_dir = _OUTPUTS_DIR / dataset
    return entries, image_dir, output_dir


def _find_image(filename: str, image_dir: Path) -> Path | None:
    candidate = image_dir / filename
    if candidate.exists():
        return candidate
    for p in image_dir.rglob(filename):
        return p
    return None


# ── CLI ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualize ODVG pipeline output on images")
    parser.add_argument("--config", "-c", default="",
                        help="Path to config.yml (for image_dir)")
    parser.add_argument("--dataset", "-d", default="",
                        help="Dataset name (reads visualize/files/{dataset}.jsonl)")
    parser.add_argument("--limit", "-n", type=int, default=0,
                        help="Max entries to visualize (0 = all)")
    parser.add_argument("--entry", "-e", type=str, default="",
                        help="Visualize a single entry by filename")
    args = parser.parse_args()

    # ── Determine input mode ──
    if args.dataset:
        entries, image_dir, output_dir = _load_entries_from_dataset(args)
    elif args.config:
        entries, image_dir, output_dir = _load_entries_from_config(args)
    else:
        print("ERROR: specify --config or --dataset")
        return 1

    # ── Filter ──
    if args.entry:
        entries = [e for e in entries
                   if e.get("image", {}).get("filename") == args.entry]
        if not entries:
            print(f"ERROR: Entry '{args.entry}' not found")
            return 1
    elif args.limit > 0:
        entries = entries[:args.limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Entries: {len(entries)}")
    print(f"Output:  {output_dir}\n")

    count = 0
    missing = 0
    small = 0
    for entry in entries:
        filename = entry.get("image", {}).get("filename", "")
        if not filename:
            continue

        image_path = _find_image(filename, image_dir)
        if image_path is None:
            print(f"  SKIP (no image): {filename}")
            missing += 1
            continue

        # Count small objects
        sub_bbox = entry.get("subject", {}).get("bbox")
        img_w = entry.get("image", {}).get("width", 0)
        img_h = entry.get("image", {}).get("height", 0)
        if sub_bbox and img_w and img_h:
            if bbox_area_ratio(sub_bbox, img_w, img_h) < 0.02:
                small += 1

        out_path = output_dir / f"{Path(filename).stem}_viz.jpg"
        draw_entry(entry, image_path, out_path)
        count += 1
        print(f"  [{count}/{len(entries)}] {filename}")

    print(f"\nDone. Visualized: {count}, Skipped: {missing}")
    if small:
        print(f"  (includes {small} small-object entries, <2% area)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
