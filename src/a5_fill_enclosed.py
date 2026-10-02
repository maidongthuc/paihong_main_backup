import os
import numpy as np
from PIL import Image
from scipy import ndimage

THRESHOLD = 254   # 0..255: <= threshold is treated as black


def fill_enclosed(img_in, img_out, threshold=THRESHOLD):
    # read the image and convert to grayscale
    gray = np.asarray(Image.open(img_in).convert("L"))

    # binary: True = black (stroke), False = white (background)
    black = gray <= threshold

    # fill white regions enclosed by a black block -> become black
    filled = ndimage.binary_fill_holes(black)

    # count the pixels that were added
    added = int(np.count_nonzero(filled & ~black))

    # export a 1-bit image: black = 0, white = 255
    out = np.where(filled, 0, 255).astype(np.uint8)
    Image.fromarray(out, mode="L").convert("1").save(img_out)

    print(f"{img_in} -> {img_out}  (added {added} pixels)")
