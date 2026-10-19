"""Mo rong / thu nho anh deu 4 phia (tren/duoi/trai/phai) n pixel."""

import cv2
import numpy as np


def expand_image(image_path, n, output_path=None, color=(255, 255, 255)):
    """Mo rong anh deu 4 phia them n pixel, vien moi to mau `color` (mac dinh trang).

    Args:
        image_path (str): duong dan anh nguon.
        n (int): so pixel mo rong moi phia.
        output_path (str): noi luu. Mac dinh ghi de len anh goc.
        color (tuple): mau vien (R, G, B). Mac dinh (255, 255, 255) - trang.

    Returns:
        str: duong dan anh da luu.
    """
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")

    r, g, b = color
    out = cv2.copyMakeBorder(
        img, n, n, n, n,
        borderType=cv2.BORDER_CONSTANT,
        value=(b, g, r),  # OpenCV dung thu tu BGR
    )

    cv2.imwrite(output_path, out)
    return output_path


def shrink_image(image_path, n, output_path=None):
    """Cat bot anh deu 4 phia n pixel (nguoc lai voi expand_image).

    Args:
        image_path (str): duong dan anh nguon.
        n (int): so pixel cat bo moi phia.
        output_path (str): noi luu. Mac dinh ghi de len anh goc.

    Returns:
        str: duong dan anh da luu.
    """
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")

    h, w = img.shape[:2]
    if 2 * n >= w or 2 * n >= h:
        raise ValueError(f"n={n} qua lon so voi anh {w}x{h}")

    out = img[n:h - n, n:w - n]

    cv2.imwrite(output_path, out)
    return output_path


if __name__ == "__main__":
    expand_image("input.png", 10, "expanded.png")
    shrink_image("expanded.png", 10, "shrunk.png")
    print("done")
