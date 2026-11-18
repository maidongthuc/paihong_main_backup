"""Bang ma bao bien 8 so -> cach tao rieng cho TUNG ma (khong dung quy tac chung 11xx-11xx).

Moi ma = (cach tao hang 1-2, cach tao hang 3-4). Anh cuoi = xen ke 2 hang row_12, 2 hang row_34.
Tat ca ma duoi day da doi chieu 0 pixel lech voi anh mau (test/test_6 .. test_12).
Them ma moi: them 1 dong vao TYPE_RECIPES.
"""

import os

import numpy as np
from PIL import Image

from src.d1_baobien_1001 import baobien_10_01
from src.d2_baobien_1012 import baobien_10_12_b
from src.d4_color import PALETTE
from src.d7_baobien_eat import baobien_eat
from src.d8_baobien_1010_0112 import interleave_rows
from src.d10_baobien_eat_1001 import baobien_eat_1001
from src.d11_baobien_eat_1001_b import baobien_eat_1001_b
from src.d14_baobien_eat_1001_c import baobien_eat_1001_c


# ---- cac cach tao 1 nhom hang (anh do/trang cung kich thuoc) ----
def _part_1001(T, CD, BG, image_path, out, work_dir, wrap):
    baobien_10_01(T_SRC=T, CD_SRC=CD, BACKGROUND_SRC=BG, image_path=image_path,
                  output_path=out, work_dir=work_dir, wrap=wrap)


def _part_1012(T, CD, BG, image_path, out, work_dir, wrap):
    baobien_10_12_b(T_SRC=T, CD_SRC=CD, BACKGROUND_SRC=BG, image_path=image_path,
                  output_path=out, work_dir=work_dir, wrap=wrap)


def _part_eat(T, CD, BG, image_path, out, work_dir, wrap):
    baobien_eat(B_SRC=CD, R_SRC=T, W_SRC=BG, image_path=image_path,
                output_path=out, work_dir=work_dir, wrap=wrap)


def _part_eat_1001(T, CD, BG, image_path, out, work_dir, wrap):
    baobien_eat_1001(T_SRC=T, CD_SRC=CD, BACKGROUND_SRC=BG, image_path=image_path,
                     output_path=out, work_dir=work_dir, wrap=wrap)


def _part_eat_1001_b(T, CD, BG, image_path, out, work_dir, wrap):
    baobien_eat_1001_b(T_SRC=T, CD_SRC=CD, BACKGROUND_SRC=BG, image_path=image_path,
                       output_path=out, work_dir=work_dir, wrap=wrap)


def _part_eat_1001_c(T, CD, BG, image_path, out, work_dir, wrap):
    baobien_eat_1001_c(T_SRC=T, CD_SRC=CD, BACKGROUND_SRC=BG, image_path=image_path,
                       output_path=out, work_dir=work_dir, wrap=wrap)


IMAGE_PARTS = {
    "1001": _part_1001,              # src/d1_baobien_1001.py
    "1012": _part_1012,              # src/d2_baobien_1012.py
    "eat": _part_eat,                # src/d7_baobien_eat.py
    "eat_1001": _part_eat_1001,      # src/d10_baobien_eat_1001.py
    "eat_1001_b": _part_eat_1001_b,  # src/d11_baobien_eat_1001_b.py
    "eat_1001_c": _part_eat_1001_c,  # src/d14_baobien_eat_1001_c.py
}


def make_stripes(width, height, path_out, n=2):
    """Soc ngang: n hang trang (PALETTE[0]), n hang do (PALETTE[1]), lap lai."""
    rows = (np.arange(height) // n) % 2
    colors = np.array([PALETTE[0], PALETTE[1]], dtype=np.uint8)
    out = np.broadcast_to(colors[rows][:, None, :], (height, width, 3))
    Image.fromarray(np.ascontiguousarray(out)).save(path_out)


def make_full_red(width, height, path_out):
    """Do toan bo (PALETTE[1])."""
    out = np.empty((height, width, 3), dtype=np.uint8)
    out[:, :] = PALETTE[1]
    Image.fromarray(out).save(path_out)


FILL_PARTS = {
    "stripes": make_stripes,   # 2 hang trang, 2 hang do
    "red": make_full_red,      # do toan bo
}


# ---- moi ma 1 cach tao: ma -> (hang 1-2, hang 3-4) ----
TYPE_RECIPES = {
    "10100112": ("eat",        "1001"),       # test_6
    "10111211": ("stripes",    "1012"),       # test_7
    "11101112": ("1012",       "stripes"),    # test_8
    "11101101": ("1001",       "red"),        # test_10 (baobien_10_01 + full red)
    "11100001": ("1001",       "red"),        # test_10 (mau X64012QB 1110-0001)
    "10110111": ("red",        "1001"),       # anh mau moi test/E48212QA EAT JC代碼1011-0111.png
    "10100101": ("eat_1001_c", "1001"),       # anh mau moi test/E48212QA EAT JC代碼1010-0101.png
}


def type_name(code):
    """'11101101' -> '1110-1101'."""
    return f"{code[:4]}-{code[4:]}"


def merge_even_odd_cols(path_even, path_odd, path_out):
    """Nguoc voi test/test_5.py split_even_odd_cols: ghep 2 anh rong W thanh 1 anh rong 2W.
    Anh odd -> cot 1,3,5,... (0-based 0,2,4,...); anh even -> cot 2,4,6,... (0-based 1,3,5,...).
    """
    even = np.asarray(Image.open(path_even).convert("RGB"))
    odd = np.asarray(Image.open(path_odd).convert("RGB"))
    if even.shape != odd.shape:
        raise ValueError(f"kich thuoc khac nhau: {even.shape} vs {odd.shape}")
    h, w, c = odd.shape
    out = np.empty((h, 2 * w, c), dtype=odd.dtype)
    out[:, 0::2] = odd
    out[:, 1::2] = even
    Image.fromarray(out).save(path_out)
    return path_out


def baobien_by_type(code, T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                    output_path, work_dir, wrap=True):
    """Tao anh bao bien cho ma 8 so `code` (khong co dau '-') theo TYPE_RECIPES."""
    if code not in TYPE_RECIPES:
        raise ValueError(f"ma {type_name(code)} chua ho tro")
    os.makedirs(work_dir, exist_ok=True)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    recipe = dict(zip(("12", "34"), TYPE_RECIPES[code]))
    paths = {key: f"{work_dir}/row_{key}.png" for key in recipe}

    # tao phan tu anh nguon truoc de biet kich thuoc cho phan soc / do
    size = None
    for key, part in recipe.items():
        if part in IMAGE_PARTS:
            IMAGE_PARTS[part](T_SRC, CD_SRC, BACKGROUND_SRC, image_path, paths[key],
                              f"{work_dir}/tmp_{key}_{part}", wrap)
            size = Image.open(paths[key]).size
    for key, part in recipe.items():
        if part in FILL_PARTS:
            FILL_PARTS[part](size[0], size[1], paths[key])

    return interleave_rows(paths["12"], paths["34"], output_path)
