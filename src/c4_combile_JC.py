import numpy as np
from PIL import Image


def interleave_columns(path_in_1, path_in_2, path_out):
    """Gom 2 image cung size thanh 1 image: xen ke cot (in1, in2, in1, in2, ...).
    Giu nguyen chieu cao, chieu rong x2.
    """
    img1 = Image.open(path_in_1).convert("RGBA")
    img2 = Image.open(path_in_2).convert("RGBA")

    # Dam bao cung size
    if img1.size != img2.size:
        img2 = img2.resize(img1.size)

    arr1 = np.array(img1)  # (H, W, C)
    arr2 = np.array(img2)  # (H, W, C)

    H, W, C = arr1.shape

    out = np.empty((H, W * 2, C), dtype=arr1.dtype)
    out[:, 0::2, :] = arr1  # cot chan lay tu in1
    out[:, 1::2, :] = arr2  # cot le lay tu in2

    Image.fromarray(out).save(path_out)
    print(f"Saved {path_out}", (H, W * 2))


if __name__ == "__main__":
    path_FF_JC = "output_4/FF_JC.png"
    path_FB_JC = "output_4/FB_JC.png"
    interleave_columns(path_FF_JC, path_FB_JC, "output_4/combined_JC.png")
