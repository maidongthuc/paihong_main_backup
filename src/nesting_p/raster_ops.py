"""
Grid masks of the pieces of file C: which cells are shoe, which are marks drawn outside the shoe,
and how much room each needs around it.
"""
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# The light blue ground of the EAT exports is background, whatever the corner pixel is
FILE_P_BACKGROUND = "#91D2E2"
# Outer border of the shoe in file C. When a piece has none of it, the border colour is
# detected from the outline instead (older exports drew it in #0000FF)
SHOE_BORDER_COLOR = "#AE14AE"
# Colours this close to a background colour are background: this also drops the near-white
# anti-aliasing just outside an outline
BACKGROUND_TOLERANCE = 12
# Colours this close to the blend line from the border colour to the background are border:
# pure #0000FF as well as its anti-aliased blends such as #7F7FFF
BORDER_TOLERANCE = 24
# Marks drawn over the border cut it (the bar of a cross lying on the toe line can hide 15 cells):
# gaps are bridged with the smallest of these sizes that closes the border
BORDER_GAP_CELLS = (4, 8, 12, 16, 24)
# When the shoe found inside the border is smaller than this share of the piece, the border was
# not closed: the whole piece then counts as shoe
MIN_SHOE_SHARE = 0.85

# Bits of a spacing mask. Two pieces fit when their spacing masks share no bit.
SHOE_BIT = 1   # the shoe grown by spacing_cells: shoe to shoe
ANY_BIT = 2    # shoe and marks grown by extras_spacing_cells: marks to anything


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip('#')
    if len(hex_color) != 6:
        raise ValueError(f"Invalid hex color format: {hex_color}")
    return int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)


def swap_colours(rgb: np.ndarray, pairs) -> np.ndarray:
    """A copy of rgb with the two colours of every (hex, hex) pair exchanged (exact matches)."""
    out = rgb.copy()
    for a_hex, b_hex in pairs:
        a, b = np.array(hex_to_rgb(a_hex), np.uint8), np.array(hex_to_rgb(b_hex), np.uint8)
        is_a, is_b = (rgb == a).all(axis=2), (rgb == b).all(axis=2)
        out[is_a], out[is_b] = b, a
    return out


def calculate_grid_size(
    width_mm: float,
    height_mm: float,
    wales_per_inch: float,
    courses_per_cm: float,
    cos_per_pixel: float
) -> tuple[int, int]:
    """
    Converts physical dimensions (mm) to knitting grid cells.
    X(EAT) = X(AI) * wales_per_inch / 25.4 -> always rounded down (212.8 -> 212)
    Y(EAT) = Y(AI) * courses_per_cm / (10 * cos_per_pixel) -> rounded normally (173.4 -> 173)
    Args:
        width_mm (float): Physical width of the piece in mm.
        height_mm (float): Physical height of the piece in mm.
        wales_per_inch (float): Number of wales (vertical stitches) per inch.
        courses_per_cm (float): Number of courses (horizontal stitches) per cm.
        cos_per_pixel (float): How many courses correspond to one pixel in the raster image.
    Returns:
        tuple: (width_cells, height_cells)
    """
    # X axis calculation
    width_cells = math.floor((width_mm / 25.4) * wales_per_inch)

    # Y axis calculation (10 * cos_per_pixel represents mm to courses scaling)
    height_cells = math.floor((height_mm / (10.0 * cos_per_pixel)) * courses_per_cm + 0.5)

    return width_cells, height_cells


def decode_image(image_bytes: bytes) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Decodes an image to RGB. Returns (rgb, transparent) where transparent marks fully transparent
    pixels (None when the image has no alpha channel).
    """
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to decode image data.")
    transparent = None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        transparent = img[:, :, 3] == 0
        img = img[:, :, :3]
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), transparent


def _fill_outer(mask: np.ndarray) -> np.ndarray:
    """Fills every outer contour of the mask, so enclosed holes count as inside."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def _outer_boundary(mask: np.ndarray) -> np.ndarray:
    """Cells of the mask with a 4-neighbour outside it."""
    p = np.pad(mask, 1)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~inner


def _edge_colour(rgb: np.ndarray) -> Tuple[int, int, int]:
    """Most common colour along the image edges: the ground the piece was exported on."""
    edges = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    colours, counts = np.unique(edges, axis=0, return_counts=True)
    return tuple(int(v) for v in colours[np.argmax(counts)])


def piece_masks(
    rgb: np.ndarray,
    bg_color_hex: Optional[str] = None,
    transparent: Optional[np.ndarray] = None,
    border_color_hex: Optional[str] = SHOE_BORDER_COLOR,
    remove_background: Optional[bool] = True,
) -> Dict:
    """
    Splits a file C image into
    - core: the shoe, every cell inside its outer border (border_color_hex, #AE14AE), its inside
      included even where it has the background colour;
    - extras: marks drawn outside the border, e.g. a cross above the toe.
    The background (the colour along the image edges, #91D2E2, or bg_color_hex when given) is neither.
    When the piece has no cell of border_color_hex (or it is None), the border colour is the most
    common colour of the piece outline.
    remove_background:
    - True: shoe drawing, the background is removed (above);
    - False: the image is not a shoe drawing (e.g. a board of fabric swatches): no colour is
      background, every cell (except fully transparent ones) is part of the piece;
    - None (auto): a shoe drawing always has a closed outline around the shoe. When the image has
      no border_color_hex cell AND no outline encloses the piece, it is a board -> as False.
      (Older shoe exports with a #0000FF outline still count as shoes: their outline is closed.)
    Returns {"core", "extras", "border_color", "warnings", "is_board"} with boolean masks.
    """
    if remove_background is False:
        return _whole_image(rgb, transparent, [])

    img = rgb.astype(np.int16)
    if bg_color_hex:
        bg_colours = [hex_to_rgb(bg_color_hex)]
    else:
        bg_colours = [_edge_colour(rgb), hex_to_rgb(FILE_P_BACKGROUND)]
    background = np.zeros(rgb.shape[:2], bool)
    for colour in bg_colours:
        background |= np.abs(img - np.array(colour)).max(axis=2) <= BACKGROUND_TOLERANCE
    if transparent is not None:
        background |= transparent

    piece = _fill_outer(~background)
    empty = np.zeros_like(piece)
    if not piece.any():
        return {"core": empty, "extras": empty, "border_color": None, "warnings": [], "is_board": False}

    warnings: List[str] = []
    border = None
    found_expected_border = False
    if border_color_hex:
        expected = np.array(hex_to_rgb(border_color_hex))
        if np.any((np.abs(img - expected).max(axis=2) <= BACKGROUND_TOLERANCE) & piece):
            border = expected.astype(np.float64)
            found_expected_border = True
    if border is None:
        # The border colour is the one the outer boundary of the piece is drawn in
        boundary_colours = rgb[_outer_boundary(piece)]
        colours, counts = np.unique(boundary_colours, axis=0, return_counts=True)
        border = colours[np.argmax(counts)].astype(np.float64)
        if border_color_hex:
            warnings.append(
                f"No {border_color_hex.upper()} border found: the outline colour "
                f"#%02X%02X%02X is used as the shoe border." % tuple(int(v) for v in border)
            )
    border_hex = "#%02X%02X%02X" % tuple(int(v) for v in border)

    # Border cells: the border colour and its blends towards the background (anti-aliasing)
    ground = np.array(bg_colours[0], np.float64)
    direction = ground - border
    t = np.clip(((img - border) @ direction) / max(float(direction @ direction), 1.0), 0.0, 1.0)
    distance = np.abs(img - (border + t[..., None] * direction)).max(axis=2)
    border_cells = (distance <= BORDER_TOLERANCE) & ~background

    # Bridge the gaps that marks drawn over the border leave, then take what the border encloses.
    # Closing only ever adds cells, and the background is cut away again, so the shoe never
    # loses cells: at worst a mark close to the border counts as shoe (more room, never less).
    for gap in BORDER_GAP_CELLS:
        size = 2 * (gap // 2) + 1
        # Pad with empty cells: OpenCV treats the outside of the image as set when eroding,
        # which would glue marks near the image edge to the shoe
        padded = np.pad(border_cells.astype(np.uint8), size)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))[size:-size, size:-size]
        core = _fill_outer(closed > 0) & piece
        if core.sum() >= MIN_SHOE_SHARE * piece.sum():
            break
    else:
        if remove_background is None and not found_expected_border:
            # no shoe border and no closed outline: a board, not a shoe -> keep every colour
            return _whole_image(rgb, transparent, [
                "No shoe outline found: the image is treated as a board (bảng vẽ), "
                "no background colour is removed."
            ])
        warnings.append(
            f"The outer border ({border_hex}) does not enclose the piece: the whole piece keeps the shoe spacing."
        )
        core = piece
    return {"core": core, "extras": piece & ~core, "border_color": border_hex, "warnings": warnings,
            "is_board": False}


def _whole_image(rgb: np.ndarray, transparent: Optional[np.ndarray], warnings: List[str]) -> Dict:
    """The whole image is the piece (a board, not a shoe): nothing is background."""
    core = np.ones(rgb.shape[:2], bool) if transparent is None else ~transparent
    return {"core": core, "extras": np.zeros_like(core), "border_color": None, "warnings": warnings,
            "is_board": True}


def load_piece(
    image_bytes: bytes,
    target_size: Optional[Tuple[int, int]] = None,
    bg_color_hex: Optional[str] = None,
    border_color_hex: Optional[str] = SHOE_BORDER_COLOR,
    remove_background: Optional[bool] = True,
) -> Dict:
    """
    Reads a file C image: its colours and masks on the grid (target_size = (width, height) in cells;
    None keeps the image size, 1 pixel = 1 cell).
    Masks are found at full resolution, then resized keeping every cell they touch.
    """
    rgb, transparent = decode_image(image_bytes)
    masks = piece_masks(rgb, bg_color_hex, transparent, border_color_hex, remove_background)
    core, extras = masks["core"], masks["extras"]
    if target_size and target_size != (rgb.shape[1], rgb.shape[0]):
        def shrink(mask):
            return cv2.resize(mask.astype(np.uint8) * 255, target_size, interpolation=cv2.INTER_AREA) > 0
        core = shrink(core)
        extras = shrink(extras) & ~core
        rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_NEAREST)
    return {
        "rgb": rgb,
        "core": core,
        "extras": extras,
        "border_color": masks["border_color"],
        "warnings": masks["warnings"],
        "is_board": masks["is_board"],
    }


def plus_grow(mask: np.ndarray, spacing_x: int, spacing_y: Optional[int] = None) -> np.ndarray:
    """
    Grows the mask along rows and columns only (a plus-shaped kernel): spacing // 2 cells up and
    left, the rest down and right. Two grown masks that do not overlap leave at least `spacing_x`
    empty cells between the original masks along every row and `spacing_y` along every column
    ("đếm theo hàng/cột"; spacing_y defaults to spacing_x).
    The arms of the plus also keep corners from meeting diagonally.
    """
    if spacing_y is None:
        spacing_y = spacing_x
    grown = mask.copy()
    for k in range(1, spacing_x - spacing_x // 2 + 1):
        grown[:, k:] |= mask[:, :-k]
    for k in range(1, spacing_x // 2 + 1):
        grown[:, :-k] |= mask[:, k:]
    for k in range(1, spacing_y - spacing_y // 2 + 1):
        grown[k:, :] |= mask[:-k, :]
    for k in range(1, spacing_y // 2 + 1):
        grown[:-k, :] |= mask[k:, :]
    return grown


def spacing_pad(spacing_cells: int, extras_spacing_cells: int, spacing_y_cells: Optional[int] = None) -> int:
    """Cells added on every side of a spacing mask: the longest arm of the growth."""
    if spacing_y_cells is None:
        spacing_y_cells = spacing_cells
    return max(spacing_cells - spacing_cells // 2, spacing_y_cells - spacing_y_cells // 2,
               extras_spacing_cells - extras_spacing_cells // 2, 0)


def spacing_mask(
    core: np.ndarray,
    extras: np.ndarray,
    spacing_cells: int,
    extras_spacing_cells: int,
    rotated: bool = False,
    spacing_y_cells: Optional[int] = None,
) -> np.ndarray:
    """
    The room a piece needs, as bits (SHOE_BIT: shoe grown by spacing_cells along rows and
    spacing_y_cells along columns, both spacing_cells by default; ANY_BIT: shoe and marks grown by
    extras_spacing_cells), padded by spacing_pad() cells on every side.
    The piece is rotated before it grows, so odd spacings stay exact for rotated pieces too.
    """
    if rotated:
        core, extras = np.rot90(core, 2), np.rot90(extras, 2)
    pad = spacing_pad(spacing_cells, extras_spacing_cells, spacing_y_cells)
    core_p = np.pad(core.astype(bool), pad)
    any_p = np.pad((core | extras).astype(bool), pad)
    mask = np.zeros(core_p.shape, np.uint8)
    mask[plus_grow(core_p, spacing_cells, spacing_y_cells)] |= SHOE_BIT
    mask[plus_grow(any_p, extras_spacing_cells)] |= ANY_BIT
    return mask
