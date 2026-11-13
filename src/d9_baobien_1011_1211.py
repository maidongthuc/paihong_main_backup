"""Bao bien ket hop soc ngang "11" voi 1001 / 1012.

Ma kieu "ABCD-EFGH": cap dau = AB+EF, cap sau = CD+GH.
    hang 1-2 = cap sau, hang 3-4 = cap dau  (da doi chieu voi anh mau).
    "1111" -> soc ngang 2 hang trang, 2 hang do
    "1001" -> baobien_10_01,  "1012" -> baobien_10_12_b

Vi du:
    1011-1211 (xx11-xx11): hang 1-2 = soc,  hang 3-4 = 1012   (test/test_7.py)
    1110-1112 (11xx-11xx): hang 1-2 = 1012, hang 3-4 = soc    (test/test_8.py)
"""

import os

import numpy as np
from PIL import Image

from src.d1_baobien_1001 import baobien_10_01
from src.d2_baobien_1012 import baobien_10_12_b
from src.d4_color import PALETTE
from src.d8_baobien_1010_0112 import interleave_rows

STRIPES = "1111"
PATTERN_FUNCS = {
    "1001": baobien_10_01,
    "1012": baobien_10_12_b,
}


def make_stripes(width, height, path_out, n=2):
    """Soc ngang: n hang trang (PALETTE[0]), n hang do (PALETTE[1]), lap lai."""
    rows = (np.arange(height) // n) % 2                        # 0,0,1,1,0,0,1,1,...
    colors = np.array([PALETTE[0], PALETTE[1]], dtype=np.uint8)
    out = np.broadcast_to(colors[rows][:, None, :], (height, width, 3))
    Image.fromarray(np.ascontiguousarray(out)).save(path_out)
    return path_out


def split_stripes_type(code):
    """'11101112' -> ('1012', '1111') = (hang 1-2, hang 3-4).
    Tra ve None neu khong phai kieu 11xx-11xx / xx11-xx11 voi xx la 1001 hoac 1012."""
    if len(code) != 8 or not code.isdigit():
        return None
    first = code[0:2] + code[4:6]     # cap dau -> hang 3-4
    second = code[2:4] + code[6:8]    # cap sau -> hang 1-2
    row_12, row_34 = second, first
    if (row_12 == STRIPES and row_34 in PATTERN_FUNCS) or \
       (row_34 == STRIPES and row_12 in PATTERN_FUNCS):
        return row_12, row_34
    return None


def baobien_stripes(T_SRC, CD_SRC, BACKGROUND_SRC, image_path, row_12_type, row_34_type,
                    output_path="output_9/result.png", work_dir="output_9", wrap=True):
    """Moi nhom 2 hang la "1111" (soc) hoac "1001"/"1012" (baobien tuong ung).
    wrap=True: anh lap vong ngang (cot 0 lay cot cuoi lam hang xom ben trai)."""
    os.makedirs(work_dir, exist_ok=True)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    paths = {"12": f"{work_dir}/row_12.png", "34": f"{work_dir}/row_34.png"}
    kinds = {"12": row_12_type, "34": row_34_type}

    # tao phan baobien truoc de biet kich thuoc cho phan soc
    size = None
    for key, kind in kinds.items():
        if kind != STRIPES:
            PATTERN_FUNCS[kind](T_SRC=T_SRC, CD_SRC=CD_SRC, BACKGROUND_SRC=BACKGROUND_SRC,
                                image_path=image_path, output_path=paths[key],
                                work_dir=f"{work_dir}/tmp_{kind}", wrap=wrap)
            size = Image.open(paths[key]).size
    if size is None:
        raise ValueError("can it nhat 1 nhom hang la 1001 hoac 1012")
    for key, kind in kinds.items():
        if kind == STRIPES:
            make_stripes(size[0], size[1], paths[key])

    return interleave_rows(paths["12"], paths["34"], output_path)


def baobien_1011_1211(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                      output_path="output_9/result.png", work_dir="output_9", wrap=True):
    """1011-1211: hang 1-2 = soc, hang 3-4 = baobien_10_12_b (giong test/test_7.py)."""
    return baobien_stripes(T_SRC, CD_SRC, BACKGROUND_SRC, image_path, STRIPES, "1012",
                           output_path=output_path, work_dir=work_dir, wrap=wrap)
