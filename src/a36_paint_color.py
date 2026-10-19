import colorsys

import cv2
import numpy as np


def _distinct_colors(n):
    """Generate n distinct RGB colors by spreading the hue evenly."""
    colors = []
    for i in range(n):
        h = (i / max(n, 1)) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


def paint_regions(image_path, output_path=None, white_threshold=245, min_enclosed_sides=3):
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
    enclosed = [lb for lb in range(1, num_labels)
                if lb not in border_labels and enclosed_sides(lb) >= min_enclosed_sides]
    print(f"Found {num_labels - 1} white region(s): "
          f"{len(enclosed)} enclosed (repainted), "
          f"{len(border_labels)} touching border (forced white)")

    # Keep the original image as-is (strokes stay exactly as in the input).
    out = img.copy()

    # White regions touching the image border -> force pure white 255,255,255.
    for lb in border_labels:
        out[labels == lb] = (255, 255, 255)

    # Each enclosed region (white area surrounded by non-white pixels) gets
    # its own distinct color.
    colors = _distinct_colors(len(enclosed))
    for i, lb in enumerate(enclosed):
        cr, cg, cb = colors[i]
        out[labels == lb] = (cb, cg, cr)  # OpenCV uses BGR order

    cv2.imwrite(output_path, out)
    return output_path


if __name__ == "__main__":
    out = paint_regions("merged.png", "output_6/output_painted.png")
    print("Saved:", out)
