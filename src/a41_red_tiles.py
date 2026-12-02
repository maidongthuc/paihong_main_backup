"""Thay cac net mau do bang chuoi o (vien do, lo trang) lien tiep.

holes=1 -> o 3x3, 1 lo:     holes=2 -> o 3x4, 2 lo trang xep doc:
            RRR                         RRR
            R.R                         R.R
            RRR                         R.R
                                        RRR

Cac o canh nhau dung chung vien: tam cach nhau 2 px theo chieu ngang,
(holes + 1) px theo chieu doc. Vd holes=1, 2 o canh nhau:
            RRRRR
            R.R.R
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


def _stamp(centers, x_range, y_range):
    """Danh dau moi pixel (cx+dx, cy+dy) voi dx in x_range, dy in y_range (khong tran mep)."""
    H, W = centers.shape
    out = np.zeros_like(centers)
    ys, xs = np.nonzero(centers)
    for dy in y_range:
        for dx in x_range:
            y, x = ys + dy, xs + dx
            ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
            out[y[ok], x[ok]] = True
    return out


def _footprint(centers, holes=1):
    """Ca o (vien + lo) quanh moi tam. Tam = lo tren cung; o rong 3, cao holes + 2."""
    return _stamp(centers, range(-1, 2), range(-1, holes + 1))


def _holes(centers, holes=1):
    """Cac pixel lo trang cua moi o: tu tam xuong duoi `holes` pixel."""
    return _stamp(centers, range(0, 1), range(0, holes))


def _drop_broken_tiles(centers, holes):
    """Bo cac o bi o khac lam hong, de MOI lo trang deu duoc vien do bao kin.

    O hong = 1 pixel cua o bi o khac de len sai mau: lo cua o nay nam tren
    vien/lo cua o khac, hoac vien cua o nay bi lo cua o khac de thanh trang.
    Bo lan luot o co nhieu pixel xung dot nhat (cap nhat lai sau moi lan bo)
    -> giu duoc nhieu o nhat co the.

    Returns (centers_moi, so_o_da_bo).
    """
    H, W = centers.shape
    cy, cx = np.nonzero(centers)
    if len(cy) == 0:
        return centers, 0
    hole_off = [(dy, 0) for dy in range(holes)]
    border_off = [(dy, dx) for dy in range(-1, holes + 1) for dx in (-1, 0, 1)
                  if (dy, dx) not in hole_off]

    def pixels(off):
        # (n_tiles, len(off)) toa do; o luon nam gon trong anh (da loc `inside`)
        return (cy[:, None] + np.array([o[0] for o in off])[None],
                cx[:, None] + np.array([o[1] for o in off])[None])

    hy, hx = pixels(hole_off)
    by, bx = pixels(border_off)
    hole_cnt = np.zeros((H, W), np.int32)
    red_cnt = np.zeros((H, W), np.int32)
    np.add.at(hole_cnt, (hy.ravel(), hx.ravel()), 1)
    np.add.at(red_cnt, (by.ravel(), bx.ravel()), 1)

    alive = np.ones(len(cy), bool)

    def conflicts(i):
        # lo cua i: chi o i duoc phep phu pixel do
        bad = ((hole_cnt[hy[i], hx[i]] > 1) | (red_cnt[hy[i], hx[i]] > 0)).sum()
        # vien cua i: khong o nao duoc dat lo len
        bad += (hole_cnt[by[i], bx[i]] > 0).sum()
        return int(bad)

    while True:
        scores = np.array([conflicts(i) if alive[i] else 0 for i in range(len(cy))])
        if scores.max() == 0:
            break
        i = int(scores.argmax())          # bo o xung dot nhieu nhat
        alive[i] = False
        np.add.at(hole_cnt, (hy[i], hx[i]), -1)
        np.add.at(red_cnt, (by[i], bx[i]), -1)

    out = np.zeros_like(centers)
    out[cy[alive], cx[alive]] = True
    return out, int((~alive).sum())


def red_lines_to_tiles(image_path, output_path=None, penalty=0.1, only_tiles=False, holes=1):
    """Thay moi net do trong anh bang chuoi o do-trang lien tiep.

    Tam cac o nam tren luoi buoc 2 px (ngang) x (holes + 1) px (doc). Moi vung
    do (lien thong 8 huong) chon 1 trong 2 x (holes + 1) do lech luoi sao cho
    cac o phu het net do nhieu nhat, it lan ra ngoai nhat (`penalty` = tru diem
    moi pixel lan ra ngoai).

    Args:
        image_path (str): anh dau vao.
        output_path (str): noi luu. Mac dinh ghi de len input.
        only_tiles (bool): True = anh nen trong suot chi chua cac o
            (vien do, tam trang); False = ve o len anh goc.
        holes (int): so lo trang trong moi o: 1 (o 3x3) hoac 2 (o 3x4, 2 lo xep doc).

    Returns:
        str: duong dan anh da luu.
    """
    if holes not in (1, 2):
        raise ValueError(f"holes must be 1 or 2, got {holes}")
    if output_path is None:
        output_path = image_path
    step_x, step_y = 2, holes + 1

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
    # chi dat o ma CA O (vien + lo) nam gon trong anh -> khong co lo trang bi ho o mep
    inside = (xs >= 1) & (xs <= W - 2) & (ys >= 1) & (ys <= H - 1 - holes)
    centers = np.zeros((H, W), bool)
    for lb in range(1, n):
        comp = labels == lb
        best, best_score = None, None
        for ox in range(step_x):
            for oy in range(step_y):
                c = comp & inside & (xs % step_x == ox) & (ys % step_y == oy)
                f = _footprint(c, holes)
                score = (f & comp).sum() - penalty * (f & ~comp).sum()
                if best_score is None or score > best_score:
                    best, best_score = c, score
        centers |= best

    centers, n_dropped = _drop_broken_tiles(centers, holes)

    if only_tiles:
        # anh moi nen trong suot (BGRA), chi co cac o do-trang
        out = np.zeros((H, W, 4), np.uint8)
        out[_footprint(centers, holes)] = RED_BGR + (255,)
        out[_holes(centers, holes)] = WHITE_BGR + (255,)
    else:
        out = img.copy()
        out[mask] = WHITE_BGR                          # xoa net do cu
        out[_footprint(centers, holes)] = RED_BGR      # ve vien do cac o
        out[_holes(centers, holes)] = WHITE_BGR        # lo trang

    print(f"Red tiles: {n - 1} red region(s), {int(centers.sum())} tile(s), {holes} hole(s)/tile"
          + (f", dropped {n_dropped} broken tile(s)" if n_dropped else ""))
    cv2.imwrite(output_path, out)
    return output_path


if __name__ == "__main__":
    red_lines_to_tiles("input.png", "output_6/red_tiles.png")
