"""Ghep 2 anh xen ke theo hang ngang: 2 hang cua anh A roi 2 hang cua anh B, lap lai.

Ket qua: chieu cao = 2 x H, chieu rong giu nguyen.
"""

import numpy as np
from PIL import Image


def interleave_rows(path_a, path_b, path_out, n=2):
    """Xen ke tung nhom `n` hang: n hang cua A, n hang cua B, n hang cua A, ..."""
    a = np.asarray(Image.open(path_a).convert("RGB"))
    b = np.asarray(Image.open(path_b).convert("RGB"))
    if a.shape != b.shape:
        raise ValueError(f"2 anh phai cung kich thuoc: {a.shape} vs {b.shape}")
    h, w, c = a.shape
    if h % n:
        raise ValueError(f"chieu cao {h} phai chia het cho {n}")

    # (h, w, c) -> (h/n, n, w, c): moi phan tu la 1 nhom n hang
    ga = a.reshape(h // n, n, w, c)
    gb = b.reshape(h // n, n, w, c)
    # dat nhom cua A va B canh nhau roi trai phang -> A, B, A, B, ...
    out = np.stack([ga, gb], axis=1).reshape(2 * h, w, c)

    Image.fromarray(out).save(path_out)
    print(f"{path_a} + {path_b} -> {path_out} ({w} x {2 * h})")
    return path_out


if __name__ == "__main__":
    interleave_rows("test/1012.png", "test/1001.png", "test/combined.png")
