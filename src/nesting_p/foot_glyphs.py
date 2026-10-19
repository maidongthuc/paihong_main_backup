"""
Foot-mark glyph library (脚部标记字库) read from nesting_p/assets/foot_glyphs/foot-mark-glyphs.ts.

Each glyph is a grid of cells, one symbol per cell (see the key at the top of the .ts file):
`.` a stitch of the box, `#` a stitch of the letter, `+` the white stitch of a checker stroke,
`_` no stitch, and fixed-colour stitches `|`, `x`, `o`, `y`, `Y`, `k`.
The box and letter colours come from the colourway.
"""
import os
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

GLYPH_SOURCE = os.path.join(os.path.dirname(__file__), "assets", "foot_glyphs", "foot-mark-glyphs.ts")

TABLE_RE = re.compile(r"const (TABLE_[A-Z0-9]+) = `\n?(.*?)\n?`;", re.DOTALL)
GLYPH_RE = re.compile(r"^= (.+?)\n(.*?)(?=^= |\Z)", re.MULTILINE | re.DOTALL)
ROW_RE = re.compile(r"^[.#+_|xoyYk]+$")

NO_STITCH = "_"

# Stitches knitted in their own colour whatever the colourway (FOOT_FIXED_STITCHES)
FIXED_STITCHES = {
    "+": "#FFFFFF",
    "|": "#656555",
    "x": "#484859",
    "o": "#FFFFFF",
    "y": "#FFFF65",
    "Y": "#FFFF89",
    "k": "#303030",
}

# FOOT_COLORWAYS: box colour, letter colour and the box colour of the mark digits
COLORWAYS = {
    "blue": {"box": "#24B2FF", "ink": "#042030", "markBox": "#692495"},
    "midBlue": {"box": "#5DA5FF", "ink": "#042030", "markBox": "#692495"},
    "lightBlue": {"box": "#C6EAFF", "ink": "#042030", "markBox": "#692495"},
    "teal": {"box": "#0099A5", "ink": "#443820", "markBox": "#0099A5"},
    "magenta": {"box": "#AE14AE", "ink": "#042030", "markBox": "#692495"},
    "magentaOrange": {"box": "#AE14AE", "ink": "#FF6500", "markBox": "#692495"},
}


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)


@lru_cache(maxsize=1)
def load_tables() -> Dict[str, Dict[str, List[str]]]:
    """
    Returns {table: {glyph_id: rows}}, table names lower-cased without the TABLE_ prefix
    (s16, s16c, e18, l24, l22, arrows, crosses, labels).
    """
    with open(GLYPH_SOURCE, encoding="utf-8") as f:
        source = f.read()
    tables: Dict[str, Dict[str, List[str]]] = {}
    for table_name, table_text in TABLE_RE.findall(source):
        glyphs: Dict[str, List[str]] = {}
        for match in GLYPH_RE.finditer(table_text):
            rows = [row.strip() for row in match.group(2).splitlines() if row.strip()]
            if not rows or len({len(row) for row in rows}) != 1 or not all(ROW_RE.fullmatch(r) for r in rows):
                raise ValueError(f"{table_name}/{match.group(1)}: malformed glyph rows")
            glyphs[match.group(1).strip()] = rows
        tables[table_name.removeprefix("TABLE_").lower()] = glyphs
    return tables


def get_glyph_rows(table: str, glyph_id: str) -> List[str]:
    tables = load_tables()
    if table not in tables or glyph_id not in tables[table]:
        raise KeyError(f"Glyph '{glyph_id}' not found in table '{table}'")
    return tables[table][glyph_id]


def find_char_glyph(table: str, char: str, strip: bool = True) -> Optional[str]:
    """
    Glyph id of a character in a table. A code strip prefers the strips' own cut of 1.
    """
    glyphs = load_tables().get(table, {})
    candidates = [char]
    if char == "1":
        candidates = (["1-strip"] if strip else []) + ["1-wide", "1-narrow", "1"]
    for glyph_id in candidates:
        if glyph_id in glyphs:
            return glyph_id
    return None


def render_glyph(rows: List[str], colorway: str = "blue", mark: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Renders a glyph to (rgb (h, w, 3) uint8, mask (h, w) bool). Cells with no stitch are
    left out of the mask so the ground shows through. Mark digits use the colourway's mark box colour.
    """
    colors = COLORWAYS[colorway]
    palette = {sym: hex_to_rgb(c) for sym, c in FIXED_STITCHES.items()}
    palette["."] = hex_to_rgb(colors["markBox"] if mark else colors["box"])
    palette["#"] = hex_to_rgb(colors["ink"])

    h, w = len(rows), len(rows[0])
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    for y, row in enumerate(rows):
        for x, sym in enumerate(row):
            if sym == NO_STITCH:
                continue
            rgb[y, x] = palette[sym]
            mask[y, x] = True
    return rgb, mask
