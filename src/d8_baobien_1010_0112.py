"""Bao bien 1010-0112 (ket hop 10-01 va 10-12), giong test/test_6.py:

1. baobien_10_01 (T, CD, BG)      -> row_34
2. baobien_eat   (B=CD, R=T, W=BG) -> row_12
3. Xen ke: 2 hang row_12, 2 hang row_34, lap lai -> anh cuoi (chieu cao x2)
"""

import os

import numpy as np
from PIL import Image

from src.d1_baobien_1001 import baobien_10_01
from src.d7_baobien_eat import baobien_eat


def interleave_rows(path_a, path_b, path_out, n=2):
    """Xen ke tung nhom `n` hang: n hang cua A, n hang cua B, ... (giong test/test_1.py)."""
    a = np.asarray(Image.open(path_a).convert("RGB"))
    b = np.asarray(Image.open(path_b).convert("RGB"))
    if a.shape != b.shape:
        raise ValueError(f"2 anh phai cung kich thuoc: {a.shape} vs {b.shape}")
    h, w, c = a.shape
    if h % n:
        raise ValueError(f"chieu cao {h} phai chia het cho {n}")
    out = np.stack([a.reshape(h // n, n, w, c), b.reshape(h // n, n, w, c)], axis=1)
    Image.fromarray(out.reshape(2 * h, w, c)).save(path_out)
    return path_out


def baobien_1010_0112(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                      output_path="output_8/result.png", work_dir="output_8", wrap=True):
    """wrap=True: anh lap vong ngang (cot 0 lay cot cuoi lam hang xom ben trai)."""
    os.makedirs(work_dir, exist_ok=True)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    row_34 = f"{work_dir}/row_34.png"
    row_12 = f"{work_dir}/row_12.png"

    baobien_10_01(T_SRC=T_SRC, CD_SRC=CD_SRC, BACKGROUND_SRC=BACKGROUND_SRC,
                  image_path=image_path, output_path=row_34,
                  work_dir=f"{work_dir}/tmp_1001", wrap=wrap)
    baobien_eat(B_SRC=CD_SRC, R_SRC=T_SRC, W_SRC=BACKGROUND_SRC,
                image_path=image_path, output_path=row_12,
                work_dir=f"{work_dir}/tmp_eat", wrap=wrap)

    return interleave_rows(row_12, row_34, output_path)
