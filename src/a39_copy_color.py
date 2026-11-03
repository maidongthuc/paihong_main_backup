"""Tao anh moi (nen trang) chi giu cac pixel mau chi dinh, doi thanh den."""

import cv2
import numpy as np


def copy_color_to_black(image_path, output_path=None, target_rgb=(255, 225, 25),
                        tolerance=15, fill_rgb=(0, 0, 255)):
    """Tao anh moi cung kich thuoc, nen trang; pixel co mau target -> den.

    Cac pixel trong anh goc co RGB gan bang ``target_rgb`` (sai lech moi kenh
    khong qua ``tolerance``) se duoc chuyen thanh mau den (0, 0, 0) tren nen
    trang. Moi pixel khac giu mau trang.

    Args:
        image_path (str): duong dan anh dau vao.
        output_path (str): noi luu. Mac dinh ghi de len input.
        target_rgb (tuple): mau can copy, theo thu tu (R, G, B).
        tolerance (int): sai lech cho phep moi kenh. 0 = khop chinh xac.
        fill_rgb (tuple): mau to cho pixel khop, theo thu tu (R, G, B).

    Returns:
        str: duong dan anh da luu.
    """
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")

    # Anh moi cung kich thuoc, nen trang.
    out = np.full_like(img, 255)

    # OpenCV dung thu tu BGR; target_rgb la (R, G, B). So sanh o int16 de
    # tranh tran so khi lay tri tuyet doi.
    r, g, b = target_rgb
    b_ch = img[:, :, 0].astype(np.int16)
    g_ch = img[:, :, 1].astype(np.int16)
    r_ch = img[:, :, 2].astype(np.int16)
    match = ((np.abs(r_ch - r) <= tolerance) &
             (np.abs(g_ch - g) <= tolerance) &
             (np.abs(b_ch - b) <= tolerance))
    n = int(match.sum())
    print(f"Matched {n} pixel(s) near rgb{target_rgb} (tol={tolerance}) -> black")

    # Cac pixel trung mau -> fill_rgb (doi sang BGR cho OpenCV).
    out[match] = fill_rgb[::-1]

    cv2.imwrite(output_path, out)
    return output_path


if __name__ == "__main__":
    out = copy_color_to_black(
        "output_6/output_painted_2.png",
        "output_6/output_copied.png",
        target_rgb=(255, 225, 25),
    )
    print("Saved:", out)
