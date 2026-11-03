"""Thay cac net mau do bang chuoi o 3x3 (vien do, tam trang) lien tiep.

Moi o:      RRR       2 o canh nhau dung chung vien (tam cach nhau 2 px):
            R.R       RRRRR
            RRR       R.R.R
                      RRRRR
"""

import cv2
import numpy as np

RED_BGR = (0, 0, 255)
WHITE_BGR = (255, 255, 255)


def _red_mask(img, min_r=200, max_gb=60):
    """Pixel do: R >= min_r, G va B <= max_gb (anh BGR)."""
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    return (r >= min_r) & (g <= max_gb) & (b <= max_gb)


def _footprint(centers):
    """Vung 3x3 quanh moi tam (mo rong 1 px moi phia)."""
    return cv2.dilate(centers.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def red_lines_to_tiles(image_path, output_path=None, penalty=0.1, only_tiles=False):
    """Thay moi net do trong anh bang chuoi o 3x3 do-trang lien tiep.

    Tam cac o nam tren luoi buoc 2 px. Moi vung do (lien thong 8 huong) chon
    1 trong 4 do lech luoi (x, y chan/le) sao cho cac o phu het net do nhieu
    nhat, it lan ra ngoai nhat (`penalty` = tru diem moi pixel lan ra ngoai).

    Args:
        image_path (str): anh dau vao.
        output_path (str): noi luu. Mac dinh ghi de len input.
        only_tiles (bool): True = anh nen trong suot chi chua cac o
            (vien do, tam trang); False = ve o len anh goc.

    Returns:
        str: duong dan anh da luu.
    """
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    H, W = img.shape[:2]

    mask = _red_mask(img)
    # lap cac lo nho 1 px (vd dau + dang rong) de net day 3 px -> 1 hang o
    #    (dem vien 2 px de mep anh khong bi them pixel do)
    padded = np.pad(mask.astype(np.uint8), 2)
    solid = cv2.morphologyEx(padded, cv2.MORPH_CLOSE,
                             np.ones((3, 3), np.uint8))[2:-2, 2:-2] > 0
    n, labels = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)

    ys, xs = np.mgrid[0:H, 0:W]
    centers = np.zeros((H, W), bool)
    for lb in range(1, n):
        comp = labels == lb
        best, best_score = None, None
        for ox in (0, 1):
            for oy in (0, 1):
                c = comp & (xs % 2 == ox) & (ys % 2 == oy)
                f = _footprint(c)
                score = (f & comp).sum() - penalty * (f & ~comp).sum()
                if best_score is None or score > best_score:
                    best, best_score = c, score
        centers |= best

    if only_tiles:
        # anh moi nen trong suot (BGRA), chi co cac o do-trang
        out = np.zeros((H, W, 4), np.uint8)
        out[_footprint(centers)] = RED_BGR + (255,)
        out[centers] = WHITE_BGR + (255,)
    else:
        out = img.copy()
        out[mask] = WHITE_BGR                # xoa net do cu
        out[_footprint(centers)] = RED_BGR   # ve vien do cac o
        out[centers] = WHITE_BGR             # tam o mau trang

    print(f"Red tiles: {n - 1} red region(s), {int(centers.sum())} tile(s)")
    cv2.imwrite(output_path, out)
    return output_path


if __name__ == "__main__":
    red_lines_to_tiles("input.png", "output_6/red_tiles.png")
