"""
File P by nesting: packs the L/R pieces of file C into one cycle of file P and renders it
(pieces, separator line "đường phân hàng" and the two code strips "thanh mã số liệu"),
one pixel per grid cell.

The package is self-contained (relative imports, glyphs under assets/), so the whole folder can be
copied as is into another project, e.g. as src/nesting_p of paihong_7.
"""
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .file_p_renderer import STRIP_WIDTH, render_file_p, strip_height, unsupported_code_chars
from .foot_glyphs import COLORWAYS
from .nesting_service import Align, RasterNestingService
from .raster_ops import SHOE_BORDER_COLOR, hex_to_rgb, load_piece, spacing_mask, spacing_pad, swap_colours

LAYOUT_STRATEGIES = ("optimal", "default_1", "default_2", "default_3", "default_4", "freeform")
# File P rule: when one more shoe fits with a margin of only 1.7 to 1.9 inch, ask the team lead
MARGIN_HINT_INCHES = (1.9, 1.8, 1.7)

DEFAULT_OPTIONS = {
    "margin_inches": 2.0,            # minimum margin on both fabric edges
    "spacing_cells": 8,              # shoe border to shoe border, counted along rows and columns
    "spacing_x_cells": None,         # along rows (left / right neighbours), default spacing_cells
    "spacing_y_cells": None,         # along columns (pieces above / below), default spacing_cells
    "extras_spacing_cells": 3,       # marks outside the shoe border (crosses) to anything else
    "wales_per_inch": 25.0,          # turns margin_inches into cells, and canvas width into mm
    "courses_per_cm": 15.5,          # with cos_per_pixel, turns the canvas height into mm
    "cos_per_pixel": 2.0,            # courses knitted per cell row
    "canvas_width_cells": 1032,      # one fabric panel
    "canvas_height_cells": None,     # freeform only: fixed cycle length (auto when None)
    "bg_color_hex": None,            # background of the C images (auto: edge colour and #91D2E2)
    # True: shoe drawings, remove the background. False: not shoe drawings (e.g. a board of fabric
    # swatches): keep every colour, the edge / (0, 0) colour included, nest the whole image as one
    # piece. None (auto): a board when there is no #AE14AE border and no closed outline
    "remove_background": None,
    "border_color_hex": SHOE_BORDER_COLOR,  # outer border of the shoe (auto-detected when missing)
    # Colours exchanged on a rotated piece: the hole details (ô màu lỗ khoét), màu 4 <-> màu 8
    "rotated_color_swaps": (("#00FF00", "#0000FF"),),
    "background_hex": "#91D2E2",     # background of file P
    # Orange dot grid on/off: False keeps the old file P (plain background, pieces not aligned)
    "background_pattern_enabled": True,
    # Background dots: origin is the marker of the first shoe (outermost column, lowest row),
    # one dot every period_x columns and period_y rows (2 x 3: [0,0] / [0,0] / [1,0])
    "background_pattern_period": (2, 3),
    "background_pattern_hex": "#EAA130",  # orange dots
    # Space the pieces out (never closer than the spacing) so every marker sits on a dot
    "align_markers_to_pattern": True,
    # Colour painted on the marker pixel of every shoe; None keeps the shoe's own colour
    "piece_marker_hex": None,
    "separator_line": True,
    "separator_rows": 4,
    "separator_extra_rows": 4,
    "separator_clearance_cells": 3,
    "separator_min_segment_cells": 10,
    "separator_edge_cells": None,    # auto: clear of the code strips
    "code_strip": True,
    "box_count": None,               # defaults to the code length, or 8
    "colorway": "blue",
    "panel_number": 1,
    "double_bed": False,
    "inset_cells": 0,
    "margin_hint": True,             # look for one more shoe with a 1.7-1.9 inch margin
}


def resolve_options(**options) -> Dict:
    """Default options overridden by the given ones (None keeps the default)."""
    unknown = set(options) - set(DEFAULT_OPTIONS)
    if unknown:
        raise ValueError(f"Unknown options: {sorted(unknown)}")
    opts = {**DEFAULT_OPTIONS, **{k: v for k, v in options.items() if v is not None}}
    for key in ("spacing_x_cells", "spacing_y_cells"):
        if opts[key] is None:
            opts[key] = opts["spacing_cells"]
    for key in ("spacing_x_cells", "spacing_y_cells", "extras_spacing_cells"):
        if opts[key] < 0:
            raise ValueError(f"{key} must be 0 or more")
    for key in ("wales_per_inch", "courses_per_cm", "cos_per_pixel"):
        if opts[key] <= 0:
            raise ValueError(f"{key} must be more than 0")
    return opts


def cells_to_mm(width_cells: int, height_cells: int, opts: Dict) -> Tuple[float, float]:
    """
    Physical size of a canvas, the inverse of raster_ops.calculate_grid_size:
    width = cells / wales_per_inch inches, height = cells * cos_per_pixel / courses_per_cm cm.
    """
    width_mm = width_cells / opts["wales_per_inch"] * 25.4
    height_mm = height_cells * opts["cos_per_pixel"] / opts["courses_per_cm"] * 10.0
    return round(width_mm, 2), round(height_mm, 2)


def _pad(opts: Dict) -> int:
    return spacing_pad(opts["spacing_x_cells"], opts["extras_spacing_cells"], opts["spacing_y_cells"])


def load_pieces_from_bytes(
    images: List[Tuple[str, bytes]],
    bg_color_hex: Optional[str] = None,
    target_sizes: Optional[List[Optional[Tuple[int, int]]]] = None,
    border_color_hex: Optional[str] = SHOE_BORDER_COLOR,
    remove_background: Optional[bool] = None,
) -> Dict:
    """
    Reads the left then the right piece once: colours, shoe and marks on the grid.
    images: [(name, image bytes), ...]; target_sizes: grid size per image (None = 1 pixel per cell).
    """
    pieces = []
    for i, (name, data) in enumerate(images):
        piece = load_piece(data, target_sizes[i] if target_sizes else None, bg_color_hex, border_color_hex,
                           remove_background)
        if not piece["core"].any():
            raise ValueError(f"No piece found in {name}: the image only has its background colour.")
        piece["name"] = name
        pieces.append(piece)
    return {"pieces": pieces}


def load_pieces(
    path_l: str,
    path_r: str,
    bg_color_hex: Optional[str] = None,
    border_color_hex: Optional[str] = SHOE_BORDER_COLOR,
    remove_background: Optional[bool] = None,
) -> Dict:
    """Reads both pieces from files (index 0 is the left piece, index 1 the right piece)."""
    images = []
    for path in (path_l, path_r):
        with open(path, "rb") as f:
            images.append((os.path.basename(path), f.read()))
    return load_pieces_from_bytes(images, bg_color_hex, border_color_hex=border_color_hex,
                                  remove_background=remove_background)


def _code_strip_settings(product_code: Optional[str], opts: Dict) -> Optional[Dict]:
    if not opts["code_strip"]:
        return None
    if product_code:
        unsupported = unsupported_code_chars(product_code)
        if unsupported:
            raise ValueError(f"Characters without a glyph in the code strip: {unsupported}")
    box_count = opts["box_count"] or (len(product_code) if product_code else 8)
    if product_code and len(product_code) > box_count:
        raise ValueError(f"Product code is longer than the {box_count} strip boxes.")
    if opts["colorway"] not in COLORWAYS:
        raise ValueError(f"colorway must be one of {list(COLORWAYS)}")
    if opts["panel_number"] not in (1, 2, 3):
        raise ValueError("panel_number must be 1, 2 or 3")
    return {
        "product_code": product_code,
        "box_count": box_count,
        "colorway": opts["colorway"],
        "panel_number": opts["panel_number"],
        "double_bed": opts["double_bed"],
        "inset_cells": opts["inset_cells"],
    }


def _marker_of(core: np.ndarray) -> Tuple[int, int]:
    """(x, y) of the marker of an upright piece: outermost shoe column, lowest row in it."""
    x = int(np.flatnonzero(core.any(axis=0))[0])
    y = int(np.flatnonzero(core[:, x])[-1])
    return x, y


def _spacing_masks(loaded: Dict, opts: Dict):
    """
    Spacing masks of each piece upright and rotated, how many rows a rotated piece moves down
    so its shoe lines up with the upright one (rows stay level on the shoe border, as in
    "viền giày của chiếc ngược đặt xuống dưới cùng", even when a cross sticks out), and the
    Align that keeps every marker on the background dot grid (anchor = marker inside the mask).
    """
    masks, level, anchors = {}, {}, {}
    pad = _pad(opts)
    for idx, piece in enumerate(loaded["pieces"]):
        h, w = piece["core"].shape
        mx, my = _marker_of(piece["core"])
        for rotated in (False, True):
            masks[(idx, rotated)] = spacing_mask(
                piece["core"], piece["extras"], opts["spacing_x_cells"], opts["extras_spacing_cells"], rotated,
                opts["spacing_y_cells"],
            )
            # A rotated piece is the marked upright piece turned 180 degrees
            ax, ay = (w - 1 - mx, h - 1 - my) if rotated else (mx, my)
            anchors[(idx, rotated)] = (ax + pad, ay + pad)
        rows = np.flatnonzero(piece["core"].any(axis=1))
        level[idx] = int(rows[0] - (piece["core"].shape[0] - 1 - rows[-1]))
    use_grid = opts["background_pattern_enabled"] and opts["align_markers_to_pattern"]
    grid = opts["background_pattern_period"] if use_grid else None
    align = Align(anchors, grid) if grid else Align()
    return masks, level, align


def _place(masks, level, strategy: str, opts: Dict, margin_inches: float, min_period: int, extra_rows: int,
           align: Optional[Align] = None):
    """Placements of the spacing masks for one strategy and margin. Returns (placements, period, detail)."""
    pad = _pad(opts)
    canvas_width = opts["canvas_width_cells"]
    # Compensate for the padding so the visible shoe starts exactly at the margin
    effective_margin = max(0, math.floor(margin_inches * opts["wales_per_inch"]) - pad)

    if strategy != "freeform":
        _, placements, period, detail = RasterNestingService.pack_matrices_default(
            masks, canvas_width, effective_margin, strategy, extra_rows, min_period, level, align
        )
        return placements, period, detail

    pieces = [(masks[(i, False)], masks[(i, True)]) for i in (0, 1)]
    period = opts["canvas_height_cells"]
    if period is None:
        _, first_set = RasterNestingService.pack_matrices_periodic_strict(
            pieces, canvas_width, 20000, effective_margin, max_sets=1, align=align
        )
        if not first_set:
            return [], 0, {}
        period = max(p["y"] + p["height"] for p in first_set) + extra_rows
    period = max(period, min_period)
    if align is not None:
        # The cycle repeats the dot grid across its cut line
        period = int(align.period_y(period))
    _, placements = RasterNestingService.pack_matrices_periodic_strict(
        pieces, canvas_width, period, effective_margin, align=align)
    if placements:
        # Split the leftover width evenly so both fabric edges get the same margin
        min_x = min(p["x"] for p in placements)
        max_x = max(p["x"] + p["width"] for p in placements)
        shift_x = effective_margin + (canvas_width - 2 * effective_margin - (max_x - min_x)) // 2 - min_x
        for p in placements:
            p["x"] += shift_x
    return placements, period, {"family": "freeform"}


def _min_gaps(placed: List[Tuple[np.ndarray, int, int]], period: int, width: int) -> Dict:
    """
    Smallest empty run between two different shoes along rows and along columns, as a check of
    spacing_x_cells / spacing_y_cells. placed: (shoe mask, x, y) per piece. Three cycles are laid
    one under the other, so a piece crossing the cut line stays in one piece and meets the next
    cycle's copies.
    """
    n = len(placed)
    label = np.zeros((3 * period, width), np.int32)
    for c in range(3):
        for k, (core, x, y) in enumerate(placed, start=1):
            top = c * period + y
            rows = core[:max(0, min(core.shape[0], 3 * period - top))]
            segment = label[top:top + rows.shape[0], x:x + core.shape[1]]
            segment[rows] = k + c * n

    def smallest(lines):
        best = None
        for line in lines:
            idx = np.flatnonzero(line)
            if len(idx) < 2:
                continue
            gaps = (np.diff(idx) - 1)[line[idx[1:]] != line[idx[:-1]]]
            if gaps.size:
                best = int(gaps.min()) if best is None else min(best, int(gaps.min()))
        return best

    return {"rows": smallest(label[period:2 * period]), "columns": smallest(label.T)}


def _mark_piece(core: np.ndarray, rgb: np.ndarray, marker_hex: Optional[str]) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Marker of an upright piece (L or R): its outermost column (smallest x) and, in that column,
    the lowest row (largest y). Painted marker_hex when given, otherwise the pixel keeps its colour.
    Rotated pieces are rotated from this copy. Returns (rgb, (x, y) of the marker).
    """
    x, y = _marker_of(core)
    if marker_hex:
        rgb = rgb.copy()
        rgb[y, x] = hex_to_rgb(marker_hex)
    return rgb, (x, y)


def layout(loaded: Dict, strategy: str, product_code: Optional[str], opts: Dict):
    """
    Nests the loaded pieces with one strategy.
    Returns (summary dict, pieces to render as (rgb, mask, x, y), code strip settings).
    """
    if strategy not in LAYOUT_STRATEGIES:
        raise ValueError(f"layout_strategy must be one of {list(LAYOUT_STRATEGIES)}")
    code_strip = _code_strip_settings(product_code, opts)
    canvas_width = opts["canvas_width_cells"]
    # The cycle must be at least as tall as the code strip; short cycles stack more rows of pairs
    min_period = strip_height(code_strip["box_count"]) if code_strip else 0
    # Extra rows in the cycle leave room for the separator line between the shoe rows
    extra_rows = opts["separator_extra_rows"] if opts["separator_line"] else 0
    pad = _pad(opts)

    masks, level, align = _spacing_masks(loaded, opts)
    placements, period, detail = _place(masks, level, strategy, opts, opts["margin_inches"], min_period, extra_rows,
                                        align)
    if not placements:
        raise ValueError("Cannot fit a pair of shoes into the canvas width.")
    problems = RasterNestingService.validate_periodic(masks, placements, period, canvas_width)
    if problems:
        raise RuntimeError("Layout check failed: " + "; ".join(problems[:3]))

    # Real pieces (without the spacing padding)
    pieces = []
    for p in placements:
        piece = loaded["pieces"][p["piece_index"]]
        core, every = piece["core"], piece["core"] | piece["extras"]
        # Marker on the upright piece; a rotated piece is the upright piece turned 180°
        rgb, (mx, my) = _mark_piece(core, piece["rgb"], opts["piece_marker_hex"])
        if p["is_rotated"]:
            core, every, rgb = np.rot90(core, 2), np.rot90(every, 2), np.rot90(rgb, 2)
            rgb = swap_colours(rgb, opts["rotated_color_swaps"])
            mx, my = core.shape[1] - 1 - mx, core.shape[0] - 1 - my
        pieces.append({"placement": p, "core": core, "mask": every, "rgb": rgb,
                       "marker": {"x": mx, "y": my}, "x": p["x"] + pad, "y": p["y"] + pad})

    separator = None
    shift_y = 0
    if opts["separator_line"]:
        edge = opts["separator_edge_cells"]
        if edge is None:
            # The separator line keeps clear of the code strips at both fabric edges
            edge = STRIP_WIDTH + code_strip["inset_cells"] + opts["separator_clearance_cells"] if code_strip else 0
        occupancy = np.zeros((period, canvas_width), dtype=np.uint8)
        for item in pieces:
            rows = (item["y"] + np.arange(item["mask"].shape[0])) % period
            occupancy[rows, item["x"]:item["x"] + item["mask"].shape[1]] |= item["mask"]
        band_start, segments = RasterNestingService.plan_separator_line(
            occupancy,
            band_rows=opts["separator_rows"],
            clearance_cells=opts["separator_clearance_cells"],
            min_segment_cells=opts["separator_min_segment_cells"],
            edge_cells=edge,
        )
        # Move the cut line of the cycle so the separator sits in the last rows of file P
        separator_y = period - opts["separator_rows"]
        shift_y = separator_y - band_start
        total_length = sum(x1 - x0 + 1 for x0, x1 in segments)
        separator = {
            "y": separator_y,
            "height": opts["separator_rows"],
            "segments": [{"x_start": x0, "x_end": x1, "length": x1 - x0 + 1} for x0, x1 in segments],
            "total_length_cells": total_length,
            "coverage_percentage": round(total_length / canvas_width * 100, 2),
        }

    render_pieces, layouts = [], []
    for item in pieces:
        y = (item["y"] + shift_y) % period
        item["y"] = y
        render_pieces.append((item["rgb"], item["mask"], item["x"], y))
        p = item["placement"]
        layouts.append({
            "file_name": loaded["pieces"][p["piece_index"]].get("name"),
            "side": "L" if p["piece_index"] == 0 else "R",
            "grid_position": {"x": item["x"], "y": y},
            "dimensions_cells": {"width": item["mask"].shape[1], "height": item["mask"].shape[0]},
            # The piece crosses the cut line of the cycle and continues at the top
            "is_split": y + item["mask"].shape[0] > period,
            "is_rotated_180": p["is_rotated"],
            # Marker pixel of the piece in file P: outermost column, lowest row
            "marker_position": {"x": item["x"] + item["marker"]["x"], "y": (y + item["marker"]["y"]) % period},
        })

    # Background dots start at the marker of the first shoe
    background_pattern = None
    if opts["background_pattern_enabled"] and opts["background_pattern_period"]:
        period_x, period_y = opts["background_pattern_period"]
        background_pattern = {
            "origin_x": layouts[0]["marker_position"]["x"],
            "origin_y": layouts[0]["marker_position"]["y"],
            "period_x": period_x,
            "period_y": period_y,
            "color_hex": opts["background_pattern_hex"],
        }
        # Markers that miss a dot (should not happen when align_markers_to_pattern is on)
        background_pattern["misaligned_markers"] = [
            {"side": item["side"], **item["marker_position"]}
            for item in layouts[1:]
            if (item["marker_position"]["x"] - background_pattern["origin_x"]) % period_x
            or (item["marker_position"]["y"] - background_pattern["origin_y"]) % period_y
        ]

    code_strips = None
    if code_strip:
        code_strips = {
            **code_strip,
            "width": STRIP_WIDTH,
            "height": strip_height(code_strip["box_count"]),
            "x_left": code_strip["inset_cells"],
            "x_right": canvas_width - STRIP_WIDTH - code_strip["inset_cells"],
            "y": 0,
        }

    pairs = len(placements) // 2
    hint = None
    if opts["margin_hint"] and strategy != "freeform":
        for inches in MARGIN_HINT_INCHES:
            if inches >= opts["margin_inches"]:
                continue
            more, more_period, _ = _place(masks, level, strategy, opts, inches, min_period, extra_rows, align)
            if more and len(more) // 2 / more_period > pairs / period + 1e-9:
                hint = {"margin_inches": inches, "total_sets_placed": len(more) // 2, "canvas_height_cells": more_period}
                break

    # Efficiency is measured on the real pieces, not on the spacing masks
    used_cells = sum(int(item["mask"].sum()) for item in pieces)
    width_mm, height_mm = cells_to_mm(canvas_width, period, opts)
    summary = {
        "layout_strategy": strategy,
        "canvas_width_cells": canvas_width,
        "canvas_height_cells": period,
        "canvas_width_mm": width_mm,
        "canvas_height_mm": height_mm,
        "total_sets_placed": pairs,
        "efficiency_percentage": round(used_cells / (canvas_width * period) * 100, 2),
        "spacing_cells": opts["spacing_cells"],
        "spacing_x_cells": opts["spacing_x_cells"],
        "spacing_y_cells": opts["spacing_y_cells"],
        "min_gap_cells": _min_gaps([(i["core"], i["x"], i["y"]) for i in pieces], period, canvas_width),
        "layout_detail": detail,
        "margin_hint": hint,
        "separator_line": separator,
        "code_strips": code_strips,
        "background_pattern": background_pattern,
        "layouts": layouts,
    }
    return summary, render_pieces, code_strip


def piece_warnings(loaded: Dict) -> List[str]:
    """Warnings found while reading the pieces (e.g. a border that does not enclose the shoe)."""
    return [f"{p.get('name')}: {w}" for p in loaded["pieces"] for w in p["warnings"]]


def render(summary: Dict, render_pieces, code_strip: Optional[Dict], opts: Dict) -> Tuple[np.ndarray, List[str]]:
    """Renders the cycle and returns (image, warnings), the margin hint included."""
    image, warnings = render_file_p(
        width=summary["canvas_width_cells"],
        height=summary["canvas_height_cells"],
        pieces=render_pieces,
        separator=summary["separator_line"],
        background_hex=opts["background_hex"],
        code_strip=code_strip,
        background_pattern=summary["background_pattern"],
    )
    pattern = summary.get("background_pattern")
    if pattern and pattern["misaligned_markers"]:
        warnings.append(
            f"{len(pattern['misaligned_markers'])} shoe markers are not on a dot of the background."
        )
    hint = summary.get("margin_hint")
    if hint:
        warnings.append(
            f"With a {hint['margin_inches']} inch margin, {hint['total_sets_placed']} pairs fit in "
            f"{hint['canvas_height_cells']} cells instead of {summary['total_sets_placed']} in "
            f"{summary['canvas_height_cells']}: ask the team lead before using it."
        )
    return image, warnings


def create_files_p_nesting(
    path_l: str,
    path_r: str,
    product_code: str,
    strategies: List[str],
    output_dir: str = "output_6",
    strip_code: Optional[str] = None,
    **options,
) -> Dict:
    """
    Writes one file P per strategy to <output_dir>/<product_code>_P_<strategy>.png.
    product_code only names the files; strip_code (mã số liệu, e.g. C95312QB) is stamped into
    the code strips, which stay empty when it is not given.
    Returns {"files": [...], "results": [...], "best_strategy": ...}; a strategy that does not fit
    gets an "error" entry instead of stopping the others.
    """
    opts = resolve_options(**options)
    code = (strip_code or "").strip().upper() or None

    # Bad input (code characters, colourway, panel number) is reported once, before any layout
    _code_strip_settings(code, opts)

    os.makedirs(output_dir, exist_ok=True)
    loaded = load_pieces(path_l, path_r, opts["bg_color_hex"], opts["border_color_hex"],
                         opts["remove_background"])
    read_warnings = piece_warnings(loaded)

    files, results = [], []
    for strategy in strategies:
        try:
            summary, render_pieces, code_strip = layout(loaded, strategy, code, opts)
        except ValueError as e:
            results.append({"layout_strategy": strategy, "error": str(e)})
            continue
        image, warnings = render(summary, render_pieces, code_strip, opts)
        path = os.path.abspath(os.path.join(output_dir, f"{product_code}_P_{strategy}.png"))
        Image.fromarray(image).save(path)
        files.append(path)
        results.append({**summary, "file": path, "warnings": read_warnings + warnings})

    rendered = [r for r in results if "error" not in r]
    best = max(rendered, key=lambda r: r["total_sets_placed"] / r["canvas_height_cells"], default=None)
    return {
        "files": files,
        "results": results,
        "best_strategy": best["layout_strategy"] if best else None,
        # per piece (L, R): True = read as a board (no background removed), False = a shoe drawing
        "is_board": [bool(p.get("is_board")) for p in loaded["pieces"]],
    }
