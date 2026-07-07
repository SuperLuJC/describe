from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def draw_bbox_on_image(image_path: Path, bbox: list[float],
                       output_path: Path, color: str = "#FF0000",
                       line_width: int = 3):
    """Draw a single bbox on the image and save to output_path.

    The bbox line is drawn OUTSIDE the object boundary so the colored
    annotation pixels never touch the object's own pixels. This prevents
    LVLMs from misinterpreting the annotation color as the object's color.
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    x1, y1, x2, y2 = [round(v) for v in bbox]
    rgb = _hex_to_rgb(color)

    # Draw from the outside in: outermost ring first, never touching the bbox edge
    for i in range(line_width):
        inset = line_width - 1 - i
        draw.rectangle(
            [x1 - line_width + inset, y1 - line_width + inset,
             x2 + line_width - inset, y2 + line_width - inset],
            outline=rgb)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def draw_subject_bbox(image_path: Path, subject_bbox: list[float],
                      output_path: Path, config: dict) -> Path:
    """Draw subject bbox (red) and return output path."""
    display = config.get("pipeline", {}).get("display", {})
    color = display.get("subject_bbox_color", "#FF0000")
    line_width = display.get("bbox_line_width", 3)
    draw_bbox_on_image(image_path, subject_bbox, output_path, color, line_width)
    return output_path


def draw_object_bbox(image_path: Path, object_bbox: list[float],
                     output_path: Path, config: dict) -> Path:
    """Draw object bbox (blue) and return output path."""
    display = config.get("pipeline", {}).get("display", {})
    color = display.get("object_bbox_color", "#0000FF")
    line_width = display.get("bbox_line_width", 3)
    draw_bbox_on_image(image_path, object_bbox, output_path, color, line_width)
    return output_path


def bbox_area_ratio(bbox: list[float], width: int, height: int) -> float:
    """Return bbox area as a fraction of total image area."""
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    return (bw * bh) / (width * height)


def crop_around_bbox(image_path: Path, bbox: list[float],
                     output_path: Path, padding_ratio: float = 0.5,
                     min_size: int = 200):
    """Crop the image around a bbox with padding, for small object zoom.

    Args:
        padding_ratio: extra margin around the bbox (0.5 = 50% expansion)
        min_size: minimum crop dimension in pixels
    """
    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size

    x1, y1, x2, y2 = [round(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1

    pad_w = int(bw * padding_ratio)
    pad_h = int(bh * padding_ratio)

    cx1 = max(0, x1 - pad_w)
    cy1 = max(0, y1 - pad_h)
    cx2 = min(img_w, x2 + pad_w)
    cy2 = min(img_h, y2 + pad_h)

    # Ensure minimum size
    if cx2 - cx1 < min_size:
        extra = (min_size - (cx2 - cx1)) // 2
        cx1 = max(0, cx1 - extra)
        cx2 = min(img_w, cx2 + extra)
    if cy2 - cy1 < min_size:
        extra = (min_size - (cy2 - cy1)) // 2
        cy1 = max(0, cy1 - extra)
        cy2 = min(img_h, cy2 + extra)

    cropped = img.crop((cx1, cy1, cx2, cy2))
    cropped.save(output_path)

    # Return the offset for bbox adjustment
    return {"offset_x": cx1, "offset_y": cy1, "crop_w": cx2 - cx1, "crop_h": cy2 - cy1}


def cleanup_annotated_images(annotated_dir: Path, filename: str):
    """Remove temp annotated images for a given entry."""
    prefix = Path(filename).stem
    for f in annotated_dir.glob(f"{prefix}_*"):
        f.unlink(missing_ok=True)
