import os
import numpy as np
from PIL import Image
from scipy import ndimage

THRESHOLD = 128           # <= threshold is treated as black
CONNECTIVITY = 2          # 1 = 4-neighbor, 2 = 8-neighbor (including diagonals)
BIG_AREA = 10000          # regions larger than this are "large"; small regions will be merged
                          # into the nearest large region


def color_table(n, seed=0):
    """Generate n distinct colors (label 0 = background -> white)."""
    rng = np.random.default_rng(seed)
    colors = np.zeros((n + 1, 3), dtype=np.uint8)
    colors[0] = (255, 255, 255)                    # background
    if n > 0:
        colors[1:] = rng.integers(0, 200, size=(n, 3), dtype=np.uint8)
    return colors


def label_regions(img_in, img_out, threshold=THRESHOLD):
    gray = np.asarray(Image.open(img_in).convert("L"))
    black = gray <= threshold                       # True = black

    structure = ndimage.generate_binary_structure(2, CONNECTIVITY)
    labels, n = ndimage.label(black, structure=structure)

    # area of each region (labels 1..n)
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    areas = counts.astype(np.int64)                 # areas[lbl], label 0 = background

    big = [lbl for lbl in range(1, n + 1) if areas[lbl] > BIG_AREA]
    small = [lbl for lbl in range(1, n + 1) if 0 < areas[lbl] <= BIG_AREA]

    # Merge each small region into the nearest large region (by pixel distance).
    # Method: for pixels not belonging to any large region, use EDT to find
    # the nearest large-region pixel and take its label -> nearest large-region label.
    remap = np.arange(n + 1)                         # remap[lbl] = target label
    if big and small:
        big_mask = np.isin(labels, big)             # True in large regions
        # index of the nearest large-region pixel for each pixel
        _, (iy, ix) = ndimage.distance_transform_edt(
            ~big_mask, return_indices=True
        )
        nearest_big_label = labels[iy, ix]          # label of the nearest large region

        for lbl in small:
            # get the most common nearest large-region label across this small region
            near_vals = nearest_big_label[labels == lbl]
            near_vals = near_vals[near_vals > 0]
            if near_vals.size:
                remap[lbl] = int(np.bincount(near_vals).argmax())
    # if there are no large regions, keep the labels unchanged (no merging)

    labels = remap[labels]                           # apply remap

    colors = color_table(n)
    rgb = colors[labels]                             # map label -> color
    Image.fromarray(rgb, mode="RGB").save(img_out)

    print(f"{img_in} -> {img_out}  "
          f"({n} vùng, {len(big)} lớn, gộp {len(small)} vùng nhỏ)")
    return n, areas
