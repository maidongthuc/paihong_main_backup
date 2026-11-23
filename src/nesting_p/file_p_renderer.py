"""
Renders one cycle of file P as an image, one pixel per grid cell:
background, nested pieces (wrapping across the cut line), separator line and the two code strips.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

from .foot_glyphs import (
    find_char_glyph,
    get_glyph_rows,
    hex_to_rgb,
    render_glyph,
)

# Code strip ("thanh mã số liệu") geometry in cells, measured on the factory's file P sample
STRIP_WIDTH = 31
FLAG_HEIGHT = 40            # arrow flag glyph, right strip only
MARK_BLOCK_HEIGHT = 36      # block holding the panel number ("số khổ"), right strip only
MARK_OFFSET = (7, 6)        # (x, y) of the mark digit inside its block
HEADER_HEIGHT = FLAG_HEIGHT + MARK_BLOCK_HEIGHT
FRAME_BORDER = 2
FRAME_PADDING_Y = 8         # frame fill between the border and the first / last box
BOX_X = 7                   # x of the character boxes inside the strip
BOX_SIZE = 16
BOX_GAP = 2

# Strip colours that are not part of the glyph colourways (taken from the sample)
FRAME_BORDER_COLOR = "#717171"
FRAME_FILL_COLOR = "#CACA6D"
MARK_BLOCK_COLOR = "#AEE271"

# Separator line: red border rows, the rows between alternate red / white holes,
# every segment beginning and ending with red
SEPARATOR_RED = "#FF0000"
SEPARATOR_WHITE = "#FFFFFF"

DEFAULT_BACKGROUND = "#91D2E2"
GLYPH_TABLE = "s16"


def strip_height(box_count: int) -> int:
    frame = 2 * (FRAME_BORDER + FRAME_PADDING_Y) + box_count * BOX_SIZE + (box_count - 1) * BOX_GAP
    return HEADER_HEIGHT + frame


def build_code_strip(
    product_code: Optional[str],
    box_count: int,
    colorway: str,
    with_header: bool,
    panel_number: int = 1,
    double_bed: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds one code strip as (rgb, mask). The right strip carries the arrow flag and the panel
    number above the frame; the left strip leaves that header empty ("xóa ô mũi tên và số khổ").
    Each character of the product code is stamped upright into its own 16-cell box.
    """
    height = strip_height(box_count)
    rgb = np.zeros((height, STRIP_WIDTH, 3), dtype=np.uint8)
    mask = np.zeros((height, STRIP_WIDTH), dtype=bool)

    def stamp(glyph_rgb, glyph_mask, x, y):
        h, w = glyph_mask.shape
        rgb[y:y + h, x:x + w][glyph_mask] = glyph_rgb[glyph_mask]
        mask[y:y + h, x:x + w] |= glyph_mask

    if with_header:
        flag = "arrow-flag-double" if double_bed else "arrow-flag"
        stamp(*render_glyph(get_glyph_rows("arrows", flag), colorway), 0, 0)

        rgb[FLAG_HEIGHT:HEADER_HEIGHT] = hex_to_rgb(MARK_BLOCK_COLOR)
        mask[FLAG_HEIGHT:HEADER_HEIGHT] = True
        mark_id = "mark-1-wide" if panel_number == 1 else f"mark-{panel_number}"
        stamp(*render_glyph(get_glyph_rows(GLYPH_TABLE, mark_id), colorway, mark=True),
              MARK_OFFSET[0], FLAG_HEIGHT + MARK_OFFSET[1])

    # Frame: border, fill, then one box per character
    frame_top = HEADER_HEIGHT
    rgb[frame_top:] = hex_to_rgb(FRAME_BORDER_COLOR)
    mask[frame_top:] = True
    rgb[frame_top + FRAME_BORDER:height - FRAME_BORDER, FRAME_BORDER:STRIP_WIDTH - FRAME_BORDER] = hex_to_rgb(FRAME_FILL_COLOR)

    empty_box = render_glyph(["." * BOX_SIZE] * BOX_SIZE, colorway)
    for i in range(box_count):
        y = frame_top + FRAME_BORDER + FRAME_PADDING_Y + i * (BOX_SIZE + BOX_GAP)
        if product_code and i < len(product_code):
            glyph_id = find_char_glyph(GLYPH_TABLE, product_code[i])
            stamp(*render_glyph(get_glyph_rows(GLYPH_TABLE, glyph_id), colorway), BOX_X, y)
        else:
            stamp(*empty_box, BOX_X, y)

    return rgb, mask


def unsupported_code_chars(product_code: str) -> List[str]:
    return sorted({c for c in product_code if find_char_glyph(GLYPH_TABLE, c) is None})


def render_file_p(
    width: int,
    height: int,
    pieces: List[Tuple[np.ndarray, np.ndarray, int, int]],
    separator: Optional[Dict],
    background_hex: str = DEFAULT_BACKGROUND,
    code_strip: Optional[Dict] = None,
    background_pattern: Optional[Dict] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    pieces: (rgb, mask, x, y) already rotated, y inside the cycle; rows past the bottom wrap to the top.
    separator: the router's separator_line dict (y, height, segments) or None.
    code_strip: {product_code, box_count, colorway, panel_number, double_bed, inset_cells} or None.
    background_pattern: {origin_x, origin_y, period_x, period_y, color_hex} or None. Every background
        cell at origin + (k * period_x, m * period_y) is painted color_hex; the rest stays background.
    Returns (rgb image (height, width, 3), warnings).
    """
    warnings: List[str] = []
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = hex_to_rgb(background_hex)
    # Cells drawn over the background (pieces, separator line, code strips)
    covered = np.zeros((height, width), dtype=bool)

    for rgb, mask, x, y in pieces:
        rows = (y + np.arange(mask.shape[0])) % height
        x_end = min(width, x + mask.shape[1])
        target = image[rows, x:x_end]
        visible = mask[:, :x_end - x]
        target[visible] = rgb[:, :x_end - x][visible]
        image[rows, x:x_end] = target
        covered[rows, x:x_end] |= visible

    if separator:
        red, white = hex_to_rgb(SEPARATOR_RED), hex_to_rgb(SEPARATOR_WHITE)
        y0, band = separator["y"], separator["height"]
        for segment in separator["segments"]:
            x0, x1 = segment["x_start"], segment["x_end"] + 1
            image[y0:y0 + band, x0:x1] = red
            covered[y0:y0 + band, x0:x1] = True
            if band > 2:
                # Red / white from the segment start: the first and last columns are red
                holes = np.arange(x1 - x0) % 2 == 1
                image[y0 + 1:y0 + band - 1, x0:x1][:, holes] = white

    if code_strip:
        strips = [
            (code_strip["inset_cells"], False),                              # left: no arrow / panel number
            (width - STRIP_WIDTH - code_strip["inset_cells"], True),         # right: arrow + panel number
        ]
        piece_cells = image.copy()
        for x, with_header in strips:
            rgb, mask = build_code_strip(
                code_strip["product_code"],
                code_strip["box_count"],
                code_strip["colorway"],
                with_header,
                code_strip["panel_number"],
                code_strip["double_bed"],
            )
            h = min(mask.shape[0], height)
            if mask.shape[0] > height:
                warnings.append(
                    f"The code strip ({mask.shape[0]} cells) is taller than the cycle ({height} cells) and was cut."
                )
            region = image[:h, x:x + STRIP_WIDTH]
            under = piece_cells[:h, x:x + STRIP_WIDTH]
            if np.any(np.any(under != hex_to_rgb(background_hex), axis=2) & mask[:h]):
                warnings.append(f"The code strip at x={x} covers part of a piece or of the separator line.")
            region[mask[:h]] = rgb[:h][mask[:h]]
            covered[:h, x:x + STRIP_WIDTH] |= mask[:h]

    if background_pattern:
        px, py = background_pattern["period_x"], background_pattern["period_y"]
        if height % py:
            warnings.append(
                f"The cycle height ({height}) is not a multiple of the background pattern period "
                f"({py}): the pattern does not line up across the cut line of the cycle."
            )
        cols = (np.arange(width) - background_pattern["origin_x"]) % px == 0
        rows = (np.arange(height) - background_pattern["origin_y"]) % py == 0
        dots = rows[:, None] & cols[None, :] & ~covered
        image[dots] = hex_to_rgb(background_pattern["color_hex"])

    return image, warnings
