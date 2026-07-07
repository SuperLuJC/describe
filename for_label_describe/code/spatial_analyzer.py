from __future__ import annotations


def _get_cell_indices(x: float, y: float, w: int, h: int) -> tuple[int, int]:
    """Return (col, row) grid indices for a point. col/row in 0,1,2."""
    h_third = w / 3
    v_third = h / 3
    col = min(2, max(0, int(x / h_third)))
    row = min(2, max(0, int(y / v_third)))
    return col, row


def _cell_intersection_area(bbox: list[float], col: int, row: int,
                             w: int, h: int) -> float:
    """Compute overlap area between bbox and grid cell (col, row)."""
    h_third = w / 3
    v_third = h / 3
    cell_x1 = col * h_third
    cell_y1 = row * v_third
    cell_x2 = cell_x1 + h_third
    cell_y2 = cell_y1 + v_third

    ix1 = max(bbox[0], cell_x1)
    iy1 = max(bbox[1], cell_y1)
    ix2 = min(bbox[2], cell_x2)
    iy2 = min(bbox[3], cell_y2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


_GRID_LABELS = ["top-left", "top-center", "top-right",
                "center-left", "center", "center-right",
                "bottom-left", "bottom-center", "bottom-right"]


def compute_grid_position(bbox: list[float], width: int, height: int) -> str:
    """Determine 9-grid position.

    Uses center-point for small/medium bboxes that fit in one cell;
    uses max-overlap-area for large bboxes that span multiple cells.
    """
    x1, y1, x2, y2 = bbox
    left_col, top_row = _get_cell_indices(x1, y1, width, height)
    right_col, bottom_row = _get_cell_indices(x2 - 1e-6, y2 - 1e-6, width, height)

    if left_col == right_col and top_row == bottom_row:
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        col, row = _get_cell_indices(cx, cy, width, height)
        return _GRID_LABELS[row * 3 + col]

    best_area = -1.0
    best_idx = 0
    for row in range(top_row, bottom_row + 1):
        for col in range(left_col, right_col + 1):
            area = _cell_intersection_area(bbox, col, row, width, height)
            if area > best_area:
                best_area = area
                best_idx = row * 3 + col

    return _GRID_LABELS[best_idx]


def compute_iou(bbox_a: list[float], bbox_b: list[float]) -> float:
    xa = max(bbox_a[0], bbox_b[0])
    ya = max(bbox_a[1], bbox_b[1])
    xb = min(bbox_a[2], bbox_b[2])
    yb = min(bbox_a[3], bbox_b[3])
    inter_area = max(0, xb - xa) * max(0, yb - ya)
    if inter_area == 0:
        return 0.0
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    return inter_area / (area_a + area_b - inter_area)


def _axis_overlap_ratio(a1: float, a2: float, b1: float, b2: float) -> float:
    """Return overlap ratio on a single axis, relative to the smaller span.

    Returns 0.0 if no overlap; 1.0 if one bbox fully contains the other on this axis.
    """
    overlap = min(a2, b2) - max(a1, b1)
    if overlap <= 0:
        return 0.0
    span_a = a2 - a1
    span_b = b2 - b1
    min_span = min(span_a, span_b)
    if min_span <= 0:
        return 0.0
    return overlap / min_span


# Diagonal directions: angle alone can be misleading when the two bboxes
# overlap significantly on the perpendicular axis.
#   upper-* / lower-*  →  check Y overlap (if they share Y, "upper"/"lower" is wrong)
#   *-left / *-right   →  check X overlap (if they share X, "left"/"right" is wrong)
_DIAGONAL_Y_CHECK = {"upper-left", "upper-right", "lower-left", "lower-right"}


import math


# 8-direction sectors: each 45°, centered on the 4 cardinals + 4 diagonals.
# Angle 0° = right (east). Image coords: x→right, y→down.
#   atan2(dy, dx): dy>0 means below, dy<0 means above.
# Sectors (clockwise):
#   right(-22.5~22.5), lower-right(22.5~67.5), below(67.5~112.5),
#   lower-left(112.5~157.5), left(157.5~-157.5),
#   upper-left(-157.5~-112.5), above(-112.5~-67.5), upper-right(-67.5~-22.5)
# ±5° buffer near sector boundaries → "near"

_SECTOR_BOUNDARIES = [
    (-22.5,   22.5,   "right"),
    ( 22.5,   67.5,   "lower-right"),
    ( 67.5,  112.5,   "below"),
    (112.5,  157.5,   "lower-left"),
    (157.5,  180.0,   "left"),
    (-180.0, -157.5,  "left"),
    (-157.5, -112.5,  "upper-left"),
    (-112.5,  -67.5,  "above"),
    (-67.5,   -22.5,  "upper-right"),
]

_EN_PHRASES = {
    "left":         "{obj} is to the left of {sub}",
    "right":        "{obj} is to the right of {sub}",
    "above":        "{obj} is above {sub}",
    "below":        "{obj} is below {sub}",
    "upper-left":   "{obj} is to the upper left of {sub}",
    "upper-right":  "{obj} is to the upper right of {sub}",
    "lower-left":   "{obj} is to the lower left of {sub}",
    "lower-right":  "{obj} is to the lower right of {sub}",
    "near":         "{obj} is near {sub}",
}

_CN_PHRASES = {
    "left":         "{obj}在{sub}的左侧",
    "right":        "{obj}在{sub}的右侧",
    "above":        "{obj}在{sub}的上方",
    "below":        "{obj}在{sub}的下方",
    "upper-left":   "{obj}在{sub}的左上方",
    "upper-right":  "{obj}在{sub}的右上方",
    "lower-left":   "{obj}在{sub}的左下方",
    "lower-right":  "{obj}在{sub}的右下方",
    "near":         "{obj}在{sub}的旁边",
}


def _angle_to_direction(angle_deg: float, boundary_tolerance: float = 5.0) -> str:
    """Classify angle into 8-direction or 'near' if within tolerance of a boundary."""
    if abs(abs(angle_deg) - 180.0) < 1e-9:
        return "left"

    for lo, hi, direction in _SECTOR_BOUNDARIES:
        if lo <= angle_deg < hi:
            dist_to_lo = abs(angle_deg - lo)
            dist_to_hi = abs(angle_deg - hi)
            if dist_to_lo < boundary_tolerance or dist_to_hi < boundary_tolerance:
                return "near"
            return direction
    return "near"


def _classify_by_extents(subject_bbox: list[float],
                         object_bbox: list[float],
                         edge_tolerance: float = 5.0) -> dict:
    """Classify spatial relation by comparing bbox *edges* (extents), not centers.

    This is more robust than center-angle for edge cases:
    - "O is to the right of S"  ←  O.left_edge >= S.right_edge (O is entirely right)
    - "O is above S"            ←  O.bottom_edge <= S.top_edge (O is entirely above)
    - Diagonals                 ←  both axes satisfy the corresponding edge conditions

    Returns dict with: direction, x_rel, y_rel, x_gap, y_gap
    """
    sx1, sy1, sx2, sy2 = subject_bbox
    ox1, oy1, ox2, oy2 = object_bbox

    # ── X-axis: compare O's horizontal edges to S's horizontal extent ──
    # O_right vs S_left:  if O is fully left of S
    # O_left vs S_right:   if O is fully right of S
    if ox2 <= sx1 + edge_tolerance:
        x_rel = "left"
        x_gap = sx1 - ox2  # positive = gap, negative = overlap past tolerance
    elif ox1 >= sx2 - edge_tolerance:
        x_rel = "right"
        x_gap = ox1 - sx2
    else:
        x_rel = "overlap"
        x_gap = 0.0

    # ── Y-axis: compare O's vertical edges to S's vertical extent ──
    if oy2 <= sy1 + edge_tolerance:
        y_rel = "above"
        y_gap = sy1 - oy2
    elif oy1 >= sy2 - edge_tolerance:
        y_rel = "below"
        y_gap = oy1 - sy2
    else:
        y_rel = "overlap"
        y_gap = 0.0

    # ── Combine axes into final direction ──
    _COMBINE = {
        ("left",   "above"):   "upper-left",
        ("left",   "below"):   "lower-left",
        ("left",   "overlap"): "left",
        ("right",  "above"):   "upper-right",
        ("right",  "below"):   "lower-right",
        ("right",  "overlap"): "right",
        ("overlap","above"):   "above",
        ("overlap","below"):   "below",
        ("overlap","overlap"): "overlapping",
    }
    direction = _COMBINE.get((x_rel, y_rel), "overlapping")

    return dict(direction=direction, x_rel=x_rel, y_rel=y_rel,
                x_gap=x_gap, y_gap=y_gap)


def _is_edge_clear(subject_bbox: list[float], object_bbox: list[float],
                    direction: str, tolerance_px: float = 5.0) -> bool:
    """Check if bbox edges are clearly separated on the axis relevant to *direction*.

    Returns True if the edge gap confirms the direction is unambiguous,
    making center-proximity less of a concern.
    """
    sx1, sy1, sx2, sy2 = subject_bbox
    ox1, oy1, ox2, oy2 = object_bbox

    # Vertical directions: check Y-axis gap
    if direction in ("above", "upper-left", "upper-right"):
        return oy2 <= sy1 + tolerance_px
    if direction in ("below", "lower-left", "lower-right"):
        return oy1 >= sy2 - tolerance_px

    # Horizontal directions: check X-axis gap
    if direction in ("left", "upper-left", "lower-left"):
        return ox2 <= sx1 + tolerance_px
    if direction in ("right", "upper-right", "lower-right"):
        return ox1 >= sx2 - tolerance_px

    return False


def classify_relation(subject_bbox: list[float], object_bbox: list[float],
                      iou_threshold: float = 0.1,
                      boundary_tolerance: float = 5.0,
                      proximity_ratio: float = 0.3) -> dict:
    """Determine spatial relation with certainty assessment.

    Primary method: extent-based (compare bbox edges). This is more robust than
    center-angle because it directly answers "is O to the right of S?" by
    checking whether O's left edge is to the right of S's right edge.

    Angle-based checks are used as supplementary validation signals.

    Returns a dict with:
        direction: 8-direction, 'near', or 'overlapping'
        certain: True if rule-based result is reliable
        reason: explanation of the decision
        angle_deg: computed angle from subject center to object center
        iou: intersection over union
        center_dist: distance between bbox centers
        subject_diag: subject bbox diagonal length
    """
    iou = compute_iou(subject_bbox, object_bbox)

    scx = (subject_bbox[0] + subject_bbox[2]) / 2
    scy = (subject_bbox[1] + subject_bbox[3]) / 2
    ocx = (object_bbox[0] + object_bbox[2]) / 2
    ocy = (object_bbox[1] + object_bbox[3]) / 2

    dx = ocx - scx
    dy = ocy - scy
    center_dist = math.sqrt(dx * dx + dy * dy)

    sw = subject_bbox[2] - subject_bbox[0]
    sh = subject_bbox[3] - subject_bbox[1]
    subject_diag = math.sqrt(sw * sw + sh * sh)

    angle_deg = math.degrees(math.atan2(dy, dx)) if (dx != 0 or dy != 0) else 0.0

    if subject_diag < 1e-9:
        return dict(direction="near", certain=False,
                    reason="subject bbox has zero area",
                    angle_deg=angle_deg, iou=iou,
                    center_dist=center_dist, subject_diag=subject_diag)

    # Criterion 1: IoU overlap — bboxes substantially overlap
    if iou > iou_threshold:
        return dict(direction="near", certain=False,
                    reason=f"IoU={iou:.3f} > threshold={iou_threshold} (overlapping)",
                    angle_deg=angle_deg, iou=iou,
                    center_dist=center_dist, subject_diag=subject_diag)

    # ── PRIMARY: extent-based classification ──
    ext = _classify_by_extents(subject_bbox, object_bbox)
    direction = ext["direction"]

    # If bboxes overlap on BOTH axes → uncertain
    if direction == "overlapping":
        return dict(direction="near", certain=False,
                    reason="bboxes overlap on both X and Y axes",
                    angle_deg=angle_deg, iou=iou,
                    center_dist=center_dist, subject_diag=subject_diag)

    # ── SUPPLEMENTARY: cross-validate with angle ──
    angle_dir = _angle_to_direction(angle_deg, boundary_tolerance)

    # Cardinal directions from extents should match angle's primary axis.
    # E.g. extents="right" but angle="below" → mismatch → uncertain.
    if not _directions_agree(direction, angle_dir):
        return dict(direction="near", certain=False,
                    reason=f"extent-based='{direction}' vs angle='{angle_dir}' disagree",
                    angle_deg=angle_deg, iou=iou,
                    center_dist=center_dist, subject_diag=subject_diag)

    # ── SUPPLEMENTARY: proximity + edge-clear guard ──
    proximity = center_dist / subject_diag
    if proximity < proximity_ratio:
        if not _is_edge_clear(subject_bbox, object_bbox, direction):
            return dict(direction="near", certain=False,
                        reason=f"proximity={proximity:.3f} < threshold={proximity_ratio} "
                               f"and edge not clear for '{direction}'",
                        angle_deg=angle_deg, iou=iou,
                        center_dist=center_dist, subject_diag=subject_diag)

    # ── SUPPLEMENTARY: angle near sector boundary → uncertain ──
    if angle_dir == "near":
        return dict(direction="near", certain=False,
                    reason=f"angle={angle_deg:.1f}° within {boundary_tolerance}° of sector boundary",
                    angle_deg=angle_deg, iou=iou,
                    center_dist=center_dist, subject_diag=subject_diag)

    # All checks passed — certain
    return dict(direction=direction, certain=True,
                reason=f"extent='{direction}', angle={angle_deg:.1f}° in '{angle_dir}', "
                       f"IoU={iou:.3f}, proximity={proximity:.3f}",
                angle_deg=angle_deg, iou=iou,
                center_dist=center_dist, subject_diag=subject_diag)


def _directions_agree(extent_dir: str, angle_dir: str) -> bool:
    """Check if extent-based and angle-based directions are compatible.

    Cardinal agreement: e.g. extents='below' should match angle in {below, lower-left, lower-right}
    Diagonal agreement: e.g. extents='upper-right' should match angle in {above, right, upper-right}
    """
    if angle_dir == "near":
        return True  # angle is ambiguous, trust extents
    if extent_dir == angle_dir:
        return True

    # Cardinal directions: check the dominant axis
    CARDINAL_GROUPS = {
        "left":  {"left", "upper-left", "lower-left"},
        "right": {"right", "upper-right", "lower-right"},
        "above": {"above", "upper-left", "upper-right"},
        "below": {"below", "lower-left", "lower-right"},
    }
    if extent_dir in CARDINAL_GROUPS:
        return angle_dir in CARDINAL_GROUPS[extent_dir]

    # Diagonal directions: angle should be in either of the two cardinal groups
    DIAGONAL_GROUPS = {
        "upper-left":  {"above", "upper-left", "left"},
        "upper-right": {"above", "upper-right", "right"},
        "lower-left":  {"below", "lower-left", "left"},
        "lower-right": {"below", "lower-right", "right"},
    }
    if extent_dir in DIAGONAL_GROUPS:
        return angle_dir in DIAGONAL_GROUPS[extent_dir]

    return False


def compute_relation(subject_bbox: list[float], object_bbox: list[float],
                     iou_threshold: float = 0.1,
                     boundary_tolerance: float = 5.0,
                     proximity_ratio: float = 0.3) -> str:
    """Determine 8-direction spatial relation between subject and object.

    Returns: left, right, above, below, upper-left, upper-right,
             lower-left, lower-right, near (for overlap, boundary, or proximity).
    """
    return classify_relation(subject_bbox, object_bbox,
                             iou_threshold, boundary_tolerance,
                             proximity_ratio)["direction"]


def compute_relation_phrase(subject_bbox: list[float],
                            object_bbox: list[float],
                            subject_desc: str,
                            object_desc: str,
                            iou_threshold: float = 0.1,
                            boundary_tolerance: float = 5.0,
                            proximity_ratio: float = 0.3,
                            lang: str = "en") -> str:
    """Generate a natural-language spatial relation phrase.

    Args:
        lang: "en" for English, "cn" for Chinese.
    """
    result = classify_relation(subject_bbox, object_bbox,
                               iou_threshold, boundary_tolerance,
                               proximity_ratio)
    phrases = _CN_PHRASES if lang == "cn" else _EN_PHRASES
    return phrases.get(result["direction"], phrases["near"]).format(
        obj=object_desc, sub=subject_desc)
