import colorsys

import cv2
import numpy as np


# Bang mau to vung (ma mau -> RGB). paint_regions(colors=...) dung lan luot
# theo thu tu ma tang dan, bat dau tu 49.
REGION_PALETTE = {
    49: [242, 206, 190], 50: [234, 161, 125], 51: [222, 117, 60], 52: [214, 72, 0],
    53: [178, 93, 48], 54: [137, 97, 72], 55: [97, 80, 72],
    57: [190, 190, 226], 58: [125, 125, 202], 59: [60, 60, 178], 60: [0, 0, 149],
    61: [48, 48, 141], 62: [72, 72, 121], 63: [72, 72, 89],
    65: [198, 234, 214], 66: [145, 214, 178], 67: [89, 194, 137],
    69: [72, 157, 109], 70: [85, 129, 105], 71: [76, 93, 85],
    73: [72, 105, 125],
    77: [109, 137, 121], 78: [101, 101, 101], 79: [149, 149, 149], 80: [202, 202, 202],
    82: [8, 44, 60], 83: [68, 56, 32], 84: [72, 72, 40],
    85: [72, 72, 60], 86: [72, 72, 72], 88: [113, 113, 113],
    96: [80, 101, 113], 97: [113, 113, 89],
    101: [255, 210, 210], 102: [234, 149, 170], 103: [222, 226, 137], 104: [182, 141, 0],
    105: [174, 226, 113], 106: [145, 210, 226], 107: [125, 182, 226], 108: [125, 149, 206],
    109: [0, 153, 165], 110: [137, 0, 125], 111: [85, 68, 97], 112: [186, 226, 234],
    113: [174, 0, 145], 114: [234, 210, 178], 115: [93, 165, 255], 116: [0, 230, 0],
    117: [170, 182, 202], 119: [0, 0, 0], 120: [97, 97, 97],
    121: [141, 141, 141], 122: [178, 178, 178], 123: [210, 210, 210], 124: [238, 238, 238],
    126: [214, 214, 214], 127: [137, 137, 137], 128: [255, 255, 242],
    129: [161, 161, 157], 130: [255, 101, 0], 131: [190, 190, 178],
    133: [214, 72, 72],
}
REGION_COLORS = [tuple(REGION_PALETTE[k]) for k in sorted(REGION_PALETTE)]


def _distinct_colors(n):
    """Generate n distinct RGB colors by spreading the hue evenly."""
    colors = []
    for i in range(n):
        h = (i / max(n, 1)) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


def paint_regions(image_path, output_path=None, white_threshold=245, min_enclosed_sides=3,
                  border_color=(255, 255, 255), colors=None, min_area=0):
    """Color white regions enclosed by non-white pixels on at least 3 sides.

    A "region" is a group of white pixels connected in the 4 directions
    (up / down / left / right). Each region is checked against the 4 image
    borders (top / bottom / left / right): a side counts as "enclosed" when
    the region does NOT touch that border. Regions enclosed on at least
    ``min_enclosed_sides`` (default 3) sides get their own distinct color.
    Regions that stay open on 2 or more sides (outer background) are left as-is,
    and the strokes themselves are kept as-is.

    Args:
        image_path (str): path to the input image.
        output_path (str): where to save. Defaults to overwriting the input.
        white_threshold (int): a pixel counts as white if all of R, G, B are
            >= this value. Only these pixels are grouped into regions.
        min_enclosed_sides (int): minimum number of borders (0-4) the region
            must NOT touch to be repainted. Default 3.
        border_color (tuple): (R, G, B) color for the outer background
            (white regions touching the image border). Default white.
        colors (list): list of (R, G, B) used in order for the enclosed
            regions (cycled if there are more regions). None = evenly spread hues.
        min_area (int): enclosed regions smaller than this many pixels are
            left as-is (not painted). Default 0 = paint all.

    Returns:
        str: the saved image path.
    """
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")

    # Region = WHITE pixels. Mask: 255 where white, 0 elsewhere (the strokes).
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    is_white = (r >= white_threshold) & (g >= white_threshold) & (b >= white_threshold)
    mask = np.where(is_white, 255, 0).astype("uint8")

    # Label connected white regions using 4-connectivity.
    num_labels, labels = cv2.connectedComponents(mask, connectivity=4)

    # For each border side, collect the region labels that touch it. A region
    # is "enclosed" on a side when it is NOT present in that side's labels.
    top = set(labels[0, :])
    bottom = set(labels[-1, :])
    left = set(labels[:, 0])
    right = set(labels[:, -1])

    # Any region touching a border is NOT fully enclosed -> forced to pure
    # white. Everything else is a candidate for repainting.
    border_labels = (top | bottom | left | right)
    border_labels.discard(0)  # 0 is the strokes, not a white region

    def enclosed_sides(lb):
        # Count how many of the 4 borders the region does NOT touch.
        return sum(lb not in side for side in (top, bottom, left, right))

    # Repaint only regions that touch NO border AND are enclosed on at least
    # ``min_enclosed_sides`` directions (a fully enclosed region touches no
    # border, so enclosed_sides == 4 >= min_enclosed_sides).
    areas = np.bincount(labels.ravel(), minlength=num_labels)
    enclosed = [lb for lb in range(1, num_labels)
                if lb not in border_labels and enclosed_sides(lb) >= min_enclosed_sides]
    n_small = sum(areas[lb] < min_area for lb in enclosed)
    enclosed = [lb for lb in enclosed if areas[lb] >= min_area]
    print(f"Found {num_labels - 1} white region(s): "
          f"{len(enclosed)} enclosed (repainted), {n_small} small (< {min_area} px, skipped), "
          f"{len(border_labels)} touching border (forced white)")

    # Keep the original image as-is (strokes stay exactly as in the input).
    out = img.copy()

    # White regions touching the image border -> border_color (default white).
    for lb in border_labels:
        out[labels == lb] = border_color[::-1]  # OpenCV uses BGR order

    # Each enclosed region (white area surrounded by non-white pixels) gets
    # its own distinct color.
    if colors is None:
        colors = _distinct_colors(len(enclosed))
    for i, lb in enumerate(enclosed):
        cr, cg, cb = colors[i % len(colors)]
        out[labels == lb] = (cb, cg, cr)  # OpenCV uses BGR order

    cv2.imwrite(output_path, out)
    return output_path


if __name__ == "__main__":
    out = paint_regions("merged.png", "output_6/output_painted.png")
    print("Saved:", out)
