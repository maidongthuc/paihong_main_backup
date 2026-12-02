"""
Layouts of file P: where each L/R piece of file C goes in one periodic cycle of the fabric.

Pieces come as spacing masks (raster_ops.spacing_mask): bit planes of the room each piece needs.
Two pieces fit side by side when their masks share no bit, so overlap tests are bitwise ANDs and
every distance computed from profiles takes the strictest bit plane.
"""
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .raster_ops import ANY_BIT, SHOE_BIT

# Safety limit when stacking more pairs per column / row to reach the code strip height
MAX_ROW_REPEATS = 64
# Bit planes of a spacing mask (a plain 0/1 mask only uses the first)
CHANNELS = (SHOE_BIT, ANY_BIT)
# Profile value of an empty row / column: far enough to never constrain anything
EMPTY = 10 ** 6
L_INDEX, R_INDEX = 0, 1
# Stagger search of default_2: coarse step, then every value around the best coarse ones
STAGGER_STEP = 6
STAGGER_REFINE = 3

Masks = Dict[Tuple[int, bool], np.ndarray]


def _ceil_to(value, residue, modulus):
    """Smallest v >= value with v ≡ residue (mod modulus); works on numpy arrays too."""
    return value + (residue - value) % modulus


class Align:
    """
    Keeps the marker of every piece (anchors[(piece_index, rotated)] = (x, y) inside its spacing
    mask) on the background dot grid: all markers congruent modulo (grid_x, grid_y).
    Distances are only ever rounded up, so the spacing never gets smaller than asked for.
    The default (grid 1 x 1) changes nothing.
    """

    def __init__(self, anchors: Optional[Dict[Tuple[int, bool], Tuple[int, int]]] = None, grid=(1, 1)):
        self.anchors = anchors or {}
        self.gx, self.gy = (int(grid[0]), int(grid[1])) if anchors else (1, 1)

    @property
    def active(self) -> bool:
        return self.gx > 1 or self.gy > 1

    def ax(self, key) -> int:
        return self.anchors.get(key, (0, 0))[0]

    def ay(self, key) -> int:
        return self.anchors.get(key, (0, 0))[1]

    def dx(self, value, a, b):
        """Smallest x step >= value from piece a to piece b that keeps both markers on the grid."""
        return _ceil_to(value, self.ax(a) - self.ax(b), self.gx)

    def dy(self, value, a, b):
        """Smallest y step >= value from piece a to piece b that keeps both markers on the grid."""
        return _ceil_to(value, self.ay(a) - self.ay(b), self.gy)

    def period_x(self, value):
        return _ceil_to(value, 0, self.gx)

    def period_y(self, value):
        return _ceil_to(value, 0, self.gy)


def _planes(mask: np.ndarray) -> List[np.ndarray]:
    return [(mask & bit) > 0 for bit in CHANNELS]


def _row_profiles(mask: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Per bit plane: right-most and left-most occupied column of every row."""
    cols = np.arange(mask.shape[1])
    profiles = []
    for plane in _planes(mask):
        has = plane.any(axis=1)
        right = np.where(has, np.max(np.where(plane, cols, -1), axis=1), -EMPTY)
        left = np.where(has, np.min(np.where(plane, cols, mask.shape[1]), axis=1), EMPTY)
        profiles.append((right.astype(np.int64), left.astype(np.int64)))
    return profiles


def _col_profiles(mask: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Per bit plane: bottom-most and top-most occupied row of every column."""
    height = mask.shape[0]
    profiles = []
    for plane in _planes(mask):
        has = plane.any(axis=0)
        bottom = np.where(has, height - 1 - np.argmax(plane[::-1], axis=0), -EMPTY)
        top = np.where(has, np.argmax(plane, axis=0), EMPTY)
        profiles.append((bottom.astype(np.int64), top.astype(np.int64)))
    return profiles


def _dx_pair(a_prof, b_prof, dy: int) -> int:
    """Smallest x shift that puts mask b (its top dy rows below a's top) clear of mask a, to its right."""
    best = 0
    for (right_a, _), (_, left_b) in zip(a_prof, b_prof):
        r0, r1 = max(0, dy), min(len(right_a), dy + len(left_b))
        if r0 < r1:
            best = max(best, int(np.max(right_a[r0:r1] - left_b[r0 - dy:r1 - dy])) + 1)
    return best


def _row_strip(masks: List[np.ndarray], xs: List[int], ys: List[int], period: int) -> np.ndarray:
    """One period of a row of masks, wrapped around in x: the row repeats every `period` cells."""
    height = max(y + m.shape[0] for m, y in zip(masks, ys))
    strip = np.zeros((height, period), np.uint8)
    for m, x, y in zip(masks, xs, ys):
        j = 0
        while j < m.shape[1]:
            column = (x + j) % period
            length = min(period - column, m.shape[1] - j)
            strip[y:y + m.shape[0], column:column + length] |= m[:, j:j + length]
            j += length
    return strip


def _dy_table(upper_prof, lower_prof, shifts: np.ndarray) -> np.ndarray:
    """
    For each horizontal shift of the lower strip (both strips repeat every `period` cells):
    the smallest vertical shift that puts the lower strip clear below the upper one.
    """
    period = len(upper_prof[0][0])
    x = np.arange(period)
    under = (x[:, None] - shifts[None, :]) % period
    best = np.zeros(len(shifts), np.int64)
    for (bottom_u, _), (_, top_l) in zip(upper_prof, lower_prof):
        best = np.maximum(best, np.max(bottom_u[:, None] - top_l[under] + 1, axis=0))
    return best


class RasterNestingService:
    @staticmethod
    def pack_matrices_periodic_strict(
        pieces: List[Tuple[np.ndarray, np.ndarray]],
        canvas_width_cells: int = 1032,
        canvas_height_cells: int = 2000,
        margin_cells: int = 20,
        max_sets: int = None,
        align: Optional["Align"] = None,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Packs pieces in strict sets ("freeform"). Each piece is given as (upright, rotated) spacing
        masks. Sorts by area (largest first) and tries the rotated mask when the upright one fails.
        Uses an atomic commit/rollback mechanism.
        align: only positions that put the piece marker on the dot grid of the first placed piece.
        """
        align = align or Align()
        gx, gy = align.gx, align.gy
        ref = None  # marker of the first placed piece
        usable_width = canvas_width_cells - (2 * margin_cells)
        canvas = np.zeros((canvas_height_cells, canvas_width_cells), dtype=np.uint8)
        placements = []

        # 1. Sort pieces by area (descending) to optimize packing (largest first)
        # We store the original index to map back to the correct file names later
        indexed_pieces = [(idx, piece) for idx, piece in enumerate(pieces)]
        indexed_pieces.sort(key=lambda x: np.count_nonzero(x[1][0]), reverse=True)

        while True:
            if max_sets is not None and (len(placements) // len(pieces)) >= max_sets:
                break

            # 2. Create a snapshot (backup) of the canvas and placements
            canvas_backup = canvas.copy()
            placements_backup = list(placements)

            set_placed_successfully = True

            # 3. Attempt to place all pieces in the current set sequentially
            for original_idx, (upright, rotated) in indexed_pieces:
                placed_current_piece = False

                # Allowed orientations: Original and rotated 180 degrees ("chiếc ngược").
                # A vertical flip would mirror the piece (L would become an R shape).
                orientations = [(upright, False), (rotated, True)]

                for piece, is_rotated in orientations:
                    ph, pw = piece.shape

                    if pw > usable_width:
                        continue # Skip orientation if it exceeds canvas width

                    ax, ay = align.ax((original_idx, is_rotated)), align.ay((original_idx, is_rotated))
                    x_first = margin_cells if ref is None else _ceil_to(margin_cells, ref[0] - ax, gx)
                    x_step = 1 if ref is None else gx

                    for y in range(canvas_height_cells):
                        if ref is not None and (y + ay - ref[1]) % gy:
                            continue
                        for x in range(x_first, canvas_width_cells - margin_cells - pw + 1, x_step):

                            # Case 1: Fits entirely within the Y boundary
                            if y + ph <= canvas_height_cells:
                                roi = canvas[y:y+ph, x:x+pw]
                                if not np.any(np.bitwise_and(roi, piece)):
                                    np.bitwise_or(roi, piece, out=roi)
                                    placements.append({
                                        "piece_index": original_idx,
                                        "x": x,
                                        "y": y,
                                        "width": pw,
                                        "height": ph,
                                        "is_rotated": is_rotated
                                    })
                                    placed_current_piece = True
                                    break

                            # Case 2: Periodic wrap-around
                            else:
                                h1 = canvas_height_cells - y
                                h2 = ph - h1
                                if h2 > canvas_height_cells:
                                    continue # Piece taller than one period
                                roi1 = canvas[y:canvas_height_cells, x:x+pw]
                                roi2 = canvas[0:h2, x:x+pw]
                                p1 = piece[:h1, :]
                                p2 = piece[h1:, :]

                                if not np.any(np.bitwise_and(roi1, p1)) and not np.any(np.bitwise_and(roi2, p2)):
                                    np.bitwise_or(roi1, p1, out=roi1)
                                    np.bitwise_or(roi2, p2, out=roi2)
                                    placements.append({
                                        "piece_index": original_idx,
                                        "x": x,
                                        "y": y,
                                        "width": pw,
                                        "height": ph,
                                        "is_rotated": is_rotated
                                    })
                                    placed_current_piece = True
                                    break

                        if placed_current_piece:
                            break # Break X loop

                    if placed_current_piece:
                        break # Break orientation loop if successfully placed

                if placed_current_piece and ref is None:
                    # The first placed piece fixes the dot grid for every next piece
                    first = placements[-1]
                    key = (first["piece_index"], first["is_rotated"])
                    ref = (first["x"] + align.ax(key), first["y"] + align.ay(key))

                # If both orientations failed, the whole set fails
                if not placed_current_piece:
                    set_placed_successfully = False
                    break

            # 4. Transaction evaluation
            if set_placed_successfully:
                # Commit: Let the while loop start the next set
                continue
            else:
                # Rollback: Restore from backup and terminate packing
                canvas = canvas_backup
                placements = placements_backup
                if not placements:
                    ref = None
                break

        return canvas, placements

    @staticmethod
    def _check_overlap(mask1: np.ndarray, mask2: np.ndarray, dx: int, dy: int) -> bool:
        """
        Checks if mask2 shifted by (dx, dy) overlaps with mask1.
        """
        x_start = max(0, dx)
        x_end = min(mask1.shape[1], dx + mask2.shape[1])
        y_start = max(0, dy)
        y_end = min(mask1.shape[0], dy + mask2.shape[0])

        if x_start < x_end and y_start < y_end:
            roi1 = mask1[y_start:y_end, x_start:x_end]
            roi2 = mask2[y_start-dy:y_end-dy, x_start-dx:x_end-dx]
            return bool(np.any(np.bitwise_and(roi1, roi2)))
        return False

    # ------------------------------------------------------------------ column lattices

    @staticmethod
    def _stack_column(
        top_mask: np.ndarray,
        bottom_mask: np.ndarray,
        align: Optional[Align] = None,
        top_key=None,
        bottom_key=None,
    ) -> Tuple[np.ndarray, int, int, int, int]:
        """
        Builds one column block: top_mask on top, bottom_mask pushed down until they no longer overlap.
        Both masks are horizontally centered on the wider one.
        align: the bottom piece moves right / down (never closer) until both markers sit on the dot grid.
        Returns: (column_canvas, x_top, y_top, x_bottom, y_bottom)
        """
        align = align or Align()
        w_max = max(top_mask.shape[1], bottom_mask.shape[1])
        x_top = (w_max - top_mask.shape[1]) // 2
        x_bottom = (w_max - bottom_mask.shape[1]) // 2
        x_bottom = x_top + int(align.dx(x_bottom - x_top, top_key, bottom_key))
        w_max = max(x_top + top_mask.shape[1], x_bottom + bottom_mask.shape[1])

        y_bottom = int(align.dy(0, top_key, bottom_key))
        while RasterNestingService._check_overlap(top_mask, bottom_mask, x_bottom - x_top, y_bottom):
            y_bottom += align.gy

        height = max(top_mask.shape[0], y_bottom + bottom_mask.shape[0])
        column = np.zeros((height, w_max), dtype=np.uint8)
        column[0:top_mask.shape[0], x_top:x_top + top_mask.shape[1]] |= top_mask
        column[y_bottom:y_bottom + bottom_mask.shape[0], x_bottom:x_bottom + bottom_mask.shape[1]] |= bottom_mask
        return column, x_top, 0, x_bottom, y_bottom

    @staticmethod
    def _is_valid_period(mask: np.ndarray, period: int) -> bool:
        """
        True if the mask repeated vertically every `period` rows never overlaps itself.
        """
        H = mask.shape[0]
        shift = period
        while shift < H:
            if np.any(np.bitwise_and(mask[shift:], mask[:H - shift])):
                return False
            shift += period
        return True

    @staticmethod
    def _valid_periods(mask: np.ndarray) -> np.ndarray:
        """
        valid[P] is True when the column repeated every P rows never overlaps itself.
        Any P >= height is always valid, so the table stops at the column height.
        """
        H = mask.shape[0]
        valid = np.zeros(H + 1, dtype=bool)
        for period in range(1, H + 1):
            valid[period] = RasterNestingService._is_valid_period(mask, period)
        return valid

    @staticmethod
    def _min_common_period(valid_tables: List[np.ndarray], extra_rows: int = 0, multiple: int = 1) -> int:
        """
        Smallest Y period for which every column tiles vertically without overlap.
        extra_rows lengthens the tightest period, e.g. to leave room for the separator line.
        multiple: the period is a multiple of it (the dot grid repeats across the cut line).
        """
        def ok(period):
            return period % multiple == 0 and all(period >= len(v) - 1 or v[period] for v in valid_tables)

        period = 1
        while not ok(period):
            period += 1
        if extra_rows <= 0:
            return period
        period += extra_rows
        while not ok(period):
            period += 1
        return period

    @staticmethod
    def _periodic_profiles(mask: np.ndarray, period: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Per bit plane: right-most / left-most occupied column for each row of the column folded
        modulo `period`.
        """
        rows = np.arange(mask.shape[0]) % period
        profiles = []
        for right, left in _row_profiles(mask):
            right_p = np.full(period, -EMPTY, dtype=np.int64)
            left_p = np.full(period, EMPTY, dtype=np.int64)
            np.maximum.at(right_p, rows, right)
            np.minimum.at(left_p, rows, left)
            profiles.append((right_p, left_p))
        return profiles

    @staticmethod
    def _dx_table(a_prof, b_prof) -> np.ndarray:
        """
        Minimal horizontal step from periodic column A to periodic column B for every vertical shift dy
        of B (index = dy mod period). Row r of A meets row (r - dy) mod period of B, which also covers
        the copies of B in the cycles above/below. The strictest bit plane wins.
        """
        period = len(a_prof[0][0])
        rows = np.arange(period)
        b_rows = (rows[:, None] - rows[None, :]) % period  # [r, dy] -> r - dy
        best = np.zeros(period, np.int64)
        for (right_a, _), (_, left_b) in zip(a_prof, b_prof):
            best = np.maximum(best, np.max(right_a[:, None] - left_b[b_rows] + 1, axis=0))
        return best

    @staticmethod
    def _build_column_types(
        masks: Masks,
        combos: List[Tuple[Tuple[int, bool], Tuple[int, bool]]],
        repeats: int = 1,
        align: Optional[Align] = None,
    ) -> List[Dict]:
        """
        Builds one column per combo ((top_index, top_rotated), (bottom_index, bottom_rotated)).
        Every column holds one L and one R, so any number of columns keeps the pairs complete.
        repeats > 1 stacks the pair that many times at its tightest pitch ("xếp 4 hàng" for repeats=2),
        which lengthens the cycle for small pieces.
        "ref" is the marker of the top piece inside the column (aligns columns on the dot grid).
        """
        align = align or Align()
        types = []
        for top_key, bottom_key in combos:
            (top_idx, top_rot), (bottom_idx, bottom_rot) = top_key, bottom_key
            top = masks[top_key]
            bottom = masks[bottom_key]
            canvas, x_top, y_top, x_bottom, y_bottom = RasterNestingService._stack_column(
                top, bottom, align, top_key, bottom_key)
            pieces = [
                (top_idx, top, x_top, y_top, top_rot),
                (bottom_idx, bottom, x_bottom, y_bottom, bottom_rot),
            ]
            valid_periods = RasterNestingService._valid_periods(canvas)
            if repeats > 1:
                # Tightest pitch that keeps the stacked pairs on the dot grid (any pitch >= height is valid)
                steps = np.arange(len(valid_periods))
                good = valid_periods & (steps % align.gy == 0) & (steps > 0)
                pitch = int(np.argmax(good)) if good.any() else int(align.period_y(canvas.shape[0]))
                stacked = np.zeros(((repeats - 1) * pitch + canvas.shape[0], canvas.shape[1]), dtype=np.uint8)
                for i in range(repeats):
                    stacked[i * pitch:i * pitch + canvas.shape[0]] |= canvas
                pieces = [(idx, mask, px, py + i * pitch, rot) for i in range(repeats) for idx, mask, px, py, rot in pieces]
                canvas = stacked
                valid_periods = RasterNestingService._valid_periods(canvas)
            types.append({
                "canvas": canvas,
                "width": canvas.shape[1],
                "valid_periods": valid_periods,
                "pieces": pieces,
                "ref": (x_top + align.ax(top_key), y_top + align.ay(top_key)),
            })
        return types

    @staticmethod
    def _best_lattice(
        types: List[Dict],
        patterns: List[Tuple[int, ...]],
        available_w: int,
        allow_stagger: bool,
        extra_rows: int = 0,
        align: Optional[Align] = None,
    ):
        """
        Searches column lattices: a pattern of 1 or 2 column types repeated across the width,
        each next column shifted down by dy (alternating +dy/-dy for 2 types).
        align: only shifts dy that keep the markers on the dot grid, steps dx rounded up to it.
        Score = columns per period row (pairs per unit of fabric length), then the shorter period,
        then the narrower layout. Returns (columns [(x, y, type_index)], period, used_width) or None.
        """
        align = align or Align()
        best = None
        best_score = None
        dx_cache = {}

        for pattern in patterns:
            if any(types[t]["width"] > available_w for t in pattern):
                continue
            period = RasterNestingService._min_common_period(
                [types[t]["valid_periods"] for t in pattern], extra_rows, align.gy
            )
            ref_x0 = types[pattern[0]]["ref"][0]
            profiles = {t: RasterNestingService._periodic_profiles(types[t]["canvas"], period) for t in set(pattern)}

            def dx_of(a, b, dy):
                key = (a, b, period)
                if key not in dx_cache:
                    dx_cache[key] = RasterNestingService._dx_table(profiles[a], profiles[b])
                return int(dx_cache[key][dy % period])

            k = len(pattern)
            for dy in (range(period) if allow_stagger else [0]):
                # The next column's marker must land on the dot grid too
                ref_y_step = 0 if k == 1 else types[pattern[1]]["ref"][1] - types[pattern[0]]["ref"][1]
                if (dy + ref_y_step) % align.gy:
                    continue
                step_dy = [dy] if k == 1 else [dy, -dy]
                cols = [(0, 0, pattern[0])]
                used_w = types[pattern[0]]["width"]
                while True:
                    i = len(cols)
                    t = pattern[i % k]
                    x_prev, y_prev, t_prev = cols[-1]
                    y = (y_prev + step_dy[(i - 1) % k]) % period
                    x = x_prev + max(1, dx_of(t_prev, t, y - y_prev))
                    # Columns further left can still reach this one when the shapes interlock deeply
                    for x_q, y_q, t_q in cols[:-1]:
                        if x - x_q < types[t_q]["width"]:
                            x = max(x, x_q + dx_of(t_q, t, y - y_q))
                    x = int(_ceil_to(x, ref_x0 - types[t]["ref"][0], align.gx))
                    if x + types[t]["width"] > available_w:
                        break
                    cols.append((x, y, t))
                    used_w = max(used_w, x + types[t]["width"])

                score = (len(cols) / period, -period, -used_w)
                if best_score is None or score > best_score:
                    best_score = score
                    best = (cols, period, used_w)

        return best

    @staticmethod
    def _column_lattice(
        masks: Masks,
        combos: List[Tuple[Tuple[int, bool], Tuple[int, bool]]],
        patterns: List[Tuple[int, ...]],
        allow_stagger: bool,
        available_w: int,
        extra_rows: int,
        min_period: int,
        align: Optional[Align] = None,
    ) -> Optional[Dict]:
        """
        Best column lattice ("xếp theo cột": each column an R/L pair). When the cycle is shorter than
        min_period (e.g. the code strip), each column stacks more pairs until it is long enough.
        Returns {"placements" (x from 0), "period", "used_w", "detail"} or None.
        """
        repeats = 1
        while True:
            types = RasterNestingService._build_column_types(masks, combos, repeats, align)
            best = RasterNestingService._best_lattice(types, patterns, available_w, allow_stagger, extra_rows, align)
            if best is None:
                return None
            cols, period, used_w = best
            if period >= min_period:
                break
            repeats += 1
            if repeats > MAX_ROW_REPEATS:
                raise ValueError(f"The cycle stays shorter than {min_period} cells even with {MAX_ROW_REPEATS} pairs per column.")

        placements = []
        for col_x, col_y, t in cols:
            for piece_index, mask, px, py, is_rotated in types[t]["pieces"]:
                placements.append({
                    "piece_index": piece_index,
                    "x": col_x + px,
                    "y": (col_y + py) % period,
                    "width": mask.shape[1],
                    "height": mask.shape[0],
                    "is_rotated": is_rotated,
                })
        return {"placements": placements, "period": period, "used_w": used_w,
                "detail": {"family": "columns", "columns": len(cols), "pairs_per_column": repeats}}

    # ------------------------------------------------------------------ row-first layouts

    @staticmethod
    def _row_first(
        masks: Masks,
        mode: str,
        available_w: int,
        extra_rows: int,
        min_period: int,
        level_offsets: Dict[int, int],
        align: Optional[Align] = None,
    ) -> Optional[Dict]:
        """
        "Xếp theo hàng trước": a row of R pieces packed as tight as the spacing allows, the row of
        L pieces under it, then the next cycle's R row.
        - default_1: every piece upright (R R R R / L L L L).
        - default_4: like default_1, but the L row sits straight under the R row (no sideways
          shift): every L directly below an R, in straight columns.
        - default_3: upright and rotated pieces alternate in each row (upright L under upright R),
          rows level: the shoes of rotated pieces line up with the upright ones (level_offsets).
        - default_2: like default_3, with rotated pieces staggered vertically by the best amount.
        The L row may shift sideways when that packs tighter (not in default_4); it never swaps
        upright for rotated.
        align: every step (in the row, L row shift and drop, row pitch, cycle) is rounded up so the
        markers of all pieces sit on the dot grid.
        Returns {"placements" (x from 0), "period", "used_w", "detail"} or None.
        """
        align = align or Align()
        alternate = mode not in ("default_1", "default_4")
        straight = mode == "default_4"     # L row straight under the R row
        prof = {key: _row_profiles(m) for key, m in masks.items()}
        height = max(m.shape[0] for m in masks.values())
        # The extra rows close the cycle, so they keep the dot grid too
        extra_rows = int(align.period_y(extra_rows))

        def evaluate(stagger: Dict[int, int]) -> Optional[Dict]:
            rows = {}
            stagger = dict(stagger)
            for idx in (R_INDEX, L_INDEX):
                up, down = (idx, False), (idx, True)
                if alternate:
                    s = stagger[idx] = int(align.dy(stagger[idx], up, down))
                    a = int(align.dx(_dx_pair(prof[up], prof[down], s), up, down))
                    b = _dx_pair(prof[down], prof[up], -s)
                    same = max(_dx_pair(prof[up], prof[up], 0), _dx_pair(prof[down], prof[down], 0))
                    rows[idx] = {"keys": [up, down], "ys": [max(0, -s), max(0, s)], "a": a,
                                 "period": int(align.period_x(max(a + b, same)))}
                else:
                    rows[idx] = {"keys": [up], "ys": [0], "a": 0,
                                 "period": int(align.period_x(_dx_pair(prof[up], prof[up], 0)))}
            period_x = max(rows[R_INDEX]["period"], rows[L_INDEX]["period"])
            if period_x <= 0:
                return None
            for row in rows.values():
                row["steps"] = [row["a"], period_x - row["a"]] if alternate else [period_x]
                xs = [0, row["a"]] if alternate else [0]
                row["strip"] = _col_profiles(
                    _row_strip([masks[k] for k in row["keys"]], xs, row["ys"], period_x)
                )

            # Sideways shifts of the L row: any for default_1; for the alternating rows only shifts
            # that keep each upright L nearer to an upright R than to a rotated one
            if straight:
                shifts = np.array([0])
            elif alternate:
                limit = (min(rows[R_INDEX]["a"], period_x - rows[R_INDEX]["a"],
                             rows[L_INDEX]["a"], period_x - rows[L_INDEX]["a"]) - 1) // 2
                shifts = np.arange(-limit, limit + 1)
            else:
                shifts = np.arange(-(period_x // 2), period_x - period_x // 2)
            # Sideways shift of the L row: its upright marker on the same dot column as the R row's
            r_up, l_up = (R_INDEX, False), (L_INDEX, False)
            on_grid = (shifts + align.ax(l_up) - align.ax(r_up)) % align.gx == 0
            if len(shifts) and not on_grid.any():
                shifts = np.arange(shifts[0] - align.gx + 1, shifts[-1] + align.gx)
                on_grid = (shifts + align.ax(l_up) - align.ax(r_up)) % align.gx == 0
            shifts = shifts[on_grid]
            if straight and len(shifts):
                # dot grid forbids 0: keep only the smallest sideways shift that is on the grid
                shifts = shifts[np.abs(shifts) == np.abs(shifts).min()][:1]
            down = _dy_table(rows[R_INDEX]["strip"], rows[L_INDEX]["strip"], shifts % period_x)
            # Drop of the L row (never closer): its upright marker on the same dot row as the R row's
            down = _ceil_to(down, rows[R_INDEX]["ys"][0] + align.ay(r_up)
                            - rows[L_INDEX]["ys"][0] - align.ay(l_up), align.gy)
            up = _dy_table(rows[L_INDEX]["strip"], rows[R_INDEX]["strip"], (-shifts) % period_x)
            self_r = int(_dy_table(rows[R_INDEX]["strip"], rows[R_INDEX]["strip"], np.array([0]))[0])
            self_l = int(_dy_table(rows[L_INDEX]["strip"], rows[L_INDEX]["strip"], np.array([0]))[0])

            # How many pieces fit in each row for every sideways shift of the L row
            limit_n = 64
            xr = np.zeros(limit_n, np.int64)
            xl = np.zeros(limit_n, np.int64)
            wr = np.zeros(limit_n, np.int64)
            wl = np.zeros(limit_n, np.int64)
            for i in range(limit_n):
                r, l = rows[R_INDEX], rows[L_INDEX]
                wr[i] = masks[r["keys"][i % len(r["keys"])]].shape[1]
                wl[i] = masks[l["keys"][i % len(l["keys"])]].shape[1]
                if i + 1 < limit_n:
                    xr[i + 1] = xr[i] + r["steps"][i % len(r["steps"])]
                    xl[i + 1] = xl[i] + l["steps"][i % len(l["steps"])]
            sh = shifts[:, None]
            used = np.maximum(xr + wr, xl + sh + wl) - np.minimum(0, sh)       # [shift, pieces - 1]
            fits = used <= available_w
            counts = fits.sum(axis=1)
            used_at = np.where(counts > 0, used[np.arange(len(shifts)), np.maximum(counts - 1, 0)], 0)

            # Row pitch (R row to the next R row) a multiple of the dot grid
            base = _ceil_to(np.maximum(down + up, max(self_r, self_l)), 0, align.gy)
            ok = (counts > 0) & (base > 0)
            if not ok.any():
                return None
            period = base + extra_rows
            repeats = np.ones(len(shifts), np.int64)
            short = period < min_period
            repeats[short] = np.ceil((min_period - extra_rows) / base[short]).astype(np.int64)
            period = np.where(short, repeats * base + extra_rows, period)
            ok &= repeats <= MAX_ROW_REPEATS
            if not ok.any():
                return None
            density = np.where(ok, counts * repeats / period, -1.0)
            # Densest first, then the smallest sideways shift, then the narrowest
            order = np.lexsort((used_at, np.abs(shifts), -density))
            i = int(order[0])
            return {"score": (float(density[i]), -abs(int(shifts[i])), -int(used_at[i])),
                    "count": int(counts[i]), "repeats": int(repeats[i]), "base": int(base[i]),
                    "period": int(period[i]), "shift": int(shifts[i]), "oy": int(down[i]),
                    "used": int(used_at[i]), "rows": rows, "stagger": dict(stagger)}

        if mode in ("default_1", "default_4"):
            best = evaluate({R_INDEX: 0, L_INDEX: 0})
        elif mode == "default_3":
            best = evaluate(dict(level_offsets))
        else:
            # Stagger every value from -height to +height: a coarse pass, then around the best ones
            results = {}

            def run(s):
                if s not in results:
                    results[s] = evaluate({R_INDEX: s, L_INDEX: s})
                return results[s]

            for s in range(-(height - 1), height, STAGGER_STEP):
                run(s)
            ranked = sorted((r["score"], s) for s, r in results.items() if r)[-3:]
            for _, s0 in ranked:
                for s in range(s0 - STAGGER_STEP + 1, s0 + STAGGER_STEP):
                    if -height < s < height:
                        run(s)
            scored = [r for r in results.values() if r]
            best = max(scored, key=lambda r: r["score"]) if scored else None
        if best is None:
            return None

        placements = []
        x0 = -min(0, best["shift"])
        for rep in range(best["repeats"]):
            y0 = rep * best["base"]
            for idx, dx, dy in ((R_INDEX, 0, 0), (L_INDEX, best["shift"], best["oy"])):
                row = best["rows"][idx]
                x = 0
                for i in range(best["count"]):
                    key = row["keys"][i % len(row["keys"])]
                    m = masks[key]
                    placements.append({
                        "piece_index": idx,
                        "x": x0 + dx + x,
                        "y": y0 + dy + row["ys"][i % len(row["ys"])],
                        "width": m.shape[1],
                        "height": m.shape[0],
                        "is_rotated": key[1],
                    })
                    x += row["steps"][i % len(row["steps"])]
        detail = {
            "family": "rows",
            "pieces_per_row": best["count"],
            "row_pairs_per_cycle": best["repeats"],
            "l_row_shift_cells": best["shift"],
        }
        if mode == "default_2":
            detail["stagger_cells"] = best["stagger"][R_INDEX]
        return {"placements": placements, "period": best["period"], "used_w": best["used"], "detail": detail}

    # ------------------------------------------------------------------ entry points

    @staticmethod
    def pack_matrices_default(
        masks: Masks,
        canvas_width_cells: int,
        margin_cells: int,
        strategy: str,
        extra_rows: int = 0,
        min_period: int = 0,
        level_offsets: Optional[Dict[int, int]] = None,
        align: Optional[Align] = None,
    ) -> Tuple[None, List[Dict], int, Dict]:
        """
        Packs the L/R pair into a periodic roll. masks: {(piece_index, rotated): spacing mask},
        piece_index 0 = left, 1 = right.
        - default_1: rows, every piece upright (R R R R / L L L L).
        - default_4: like default_1, the L row straight under the R row (straight columns).
        - default_3: rows alternating upright / rotated pieces, rows level.
        - default_2: like default_3 with the best vertical stagger; the column lattice with stagger
          is tried too and the denser one is kept.
        - optimal: every row layout and every column lattice (any R/L order, any orientation), densest.
        The cycle includes extra_rows (room for the separator line) and is at least min_period long
        (the code strip): short cycles stack more rows of pairs.
        align: keeps the marker of every piece on the background dot grid (steps only grow).
        Returns: (None, placements, cycle_height, detail); placements are empty when nothing fits.
        """
        available_w = canvas_width_cells - 2 * margin_cells
        level_offsets = level_offsets or {L_INDEX: 0, R_INDEX: 0}
        up_down = [((R_INDEX, False), (L_INDEX, False)), ((R_INDEX, True), (L_INDEX, True))]

        candidates = []
        if strategy in ("default_1", "default_4", "default_3", "default_2", "optimal"):
            modes = ["default_1", "default_3", "default_2"] if strategy == "optimal" else [strategy]
            for mode in modes:
                candidates.append(RasterNestingService._row_first(
                    masks, mode, available_w, extra_rows, min_period, level_offsets, align))
        if strategy == "default_2":
            candidates.append(RasterNestingService._column_lattice(
                masks, up_down, [(0, 1)], True, available_w, extra_rows, min_period, align))
        elif strategy == "optimal":
            combos = [
                ((top, top_rot), (bottom, bottom_rot))
                for top, bottom in ((R_INDEX, L_INDEX), (L_INDEX, R_INDEX))
                for top_rot in (False, True)
                for bottom_rot in (False, True)
            ]
            n = len(combos)
            patterns = [(a,) for a in range(n)] + [(a, b) for a in range(n) for b in range(n) if a != b]
            candidates.append(RasterNestingService._column_lattice(
                masks, combos, patterns, True, available_w, extra_rows, min_period, align))
        elif strategy not in ("default_1", "default_4", "default_3", "default_2"):
            return None, [], 0, {}

        candidates = [c for c in candidates if c and c["placements"]]
        if not candidates:
            return None, [], 0, {}
        best = max(candidates, key=lambda c: (len(c["placements"]) / c["period"], -c["used_w"]))

        # Split the leftover width evenly so both fabric edges get the same margin
        start_x = margin_cells + (available_w - best["used_w"]) // 2
        placements = [{**p, "x": p["x"] + start_x, "y": p["y"] % best["period"]} for p in best["placements"]]
        return None, placements, best["period"], best["detail"]

    @staticmethod
    def validate_periodic(masks: Masks, placements: List[Dict], period: int, canvas_width: int) -> List[str]:
        """
        Pixel-exact check of a layout: no two spacing masks share a bit anywhere in the cycle,
        the cut line included, and every mask stays inside the canvas. Returns the problems found.
        """
        canvas = np.zeros((period, canvas_width), np.uint8)
        problems = []
        for i, p in enumerate(placements):
            m = masks[(p["piece_index"], p["is_rotated"])]
            x, y = p["x"], p["y"]
            if x < 0 or x + m.shape[1] > canvas_width:
                problems.append(f"piece {i} leaves the canvas")
                continue
            for r, row in zip((y + np.arange(m.shape[0])) % period, m):
                segment = canvas[r, x:x + m.shape[1]]
                if np.any(segment & row):
                    problems.append(f"piece {i} is too close to another piece at row {int(r)}")
                    break
                segment |= row
        return problems

    @staticmethod
    def plan_separator_line(
        occupancy: np.ndarray,
        band_rows: int = 4,
        clearance_cells: int = 3,
        min_segment_cells: int = 10,
        edge_cells: int = 0
    ) -> Tuple[int, List[Tuple[int, int]]]:
        """
        Plans the separator line ("đường phân hàng") of one periodic cycle.
        The line is a horizontal band of band_rows rows, broken into segments wherever a piece
        comes closer than clearance_cells empty cells. Every band position of the cycle is tried
        and the one giving the longest total line is kept.
        occupancy: (period, width) array, non-zero where a piece (unpadded) covers the cell.
        Every segment has an odd length, so it begins and ends with a red column.
        Returns: (band_start_row, [(x_start, x_end_inclusive), ...]).
        """
        period, width = occupancy.shape
        blocked = (occupancy > 0).astype(np.uint8)

        # Grow every piece by the clearance; tile vertically so the growth wraps across the cut line
        if clearance_cells > 0:
            reps = clearance_cells // period + 1
            tiled = np.vstack([blocked] * (2 * reps + 1))
            kernel = np.ones((2 * clearance_cells + 1, 2 * clearance_cells + 1), np.uint8)
            blocked = cv2.dilate(tiled, kernel)[reps * period:(reps + 1) * period]
        blocked = blocked > 0

        # band_blocked[b, x]: column x is unusable for a band starting at row b
        band_blocked = np.zeros_like(blocked)
        for i in range(band_rows):
            band_blocked |= np.roll(blocked, -i, axis=0)
        if edge_cells > 0:
            band_blocked[:, :edge_cells] = True
            band_blocked[:, width - edge_cells:] = True

        best_start, best_segments, best_total = period - band_rows, [], -1
        # Start with the current bottom position so an equally good layout is not shifted
        for b in [(period - band_rows + k) % period for k in range(period)]:
            free = np.concatenate(([0], (~band_blocked[b]).astype(np.int8), [0]))
            edges = np.diff(free)
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0] - 1
            # Holes alternate red / white from the first column: an odd length begins and ends in red
            ends = ends - (ends - starts) % 2
            segments = [(int(x0), int(x1)) for x0, x1 in zip(starts, ends) if x1 - x0 + 1 >= min_segment_cells]
            total = sum(x1 - x0 + 1 for x0, x1 in segments)
            if total > best_total:
                best_start, best_segments, best_total = b, segments, total

        return best_start, best_segments
