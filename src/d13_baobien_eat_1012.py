"""Bao bien EAT 1012 (phan 1012 cua ma 1110-1112): anh bao bien 3 mau -> anh EAT 4 mau cung
kich thuoc -> do/trang (cao gap doi).
Vi du buoc EAT: test/JC代碼1110-1112/X64012QA包邊圖檔.png -> test/JC代碼1110-1112/X6401_3.png

Quy luat (x, y tinh tu 0, anh lap vong ngang). K = mau khoa cua cot x, J = mau con lai:
    cot chan: K = CD, J = T        cot le: K = T, J = CD

  Hang le (y % 2 = 1): xet x-1 (trai) va x
      x = K, trai = K   -> 33 cam      x = K, trai != K  -> 35 xanh la
      x != K, trai = K  -> 34 vang     x != K, trai != K -> 32 do

  Hang chan (y % 2 = 0): chi xet x-2 va x-1 (bang EVEN_ROW_RULE ben duoi)

  Cot 0 (bien trai): neu pixel nguon la CD -> hang chan 35 xanh la, hang le 32 do
      (khong theo hang xom; chi ap dung khi fix_first_col=True)

Doi sang do/trang (0 = trang, 1 = do):
    GREEN [1][1], ORANGE [1][0], RED [0][1], YELLOW [0][0]

Pipeline (giong src/d10_baobien_eat_1001.py):
  1. remap_colors_pattern: ma = (mau goc, hang chan/le, cot chan/le)  -> 12 ma (PALETTE 2..13)
  2. recolor_by_left_neighbor lan 1:
       hang le  -> ra thang mau cuoi
       hang chan-> ma trung gian (PALETTE 14..31) = (mau x-1, mau x, cot chan/le)
  3. recolor_by_left_neighbor lan 2 (hang chan): doc ma pixel trai = (x-2, x-1) -> mau cuoi
  4. cot 0 (neu fix_first_col)
  5. remap_colors_upscale -> do/trang
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # cho phep chay truc tiep file
from PIL import Image

from src.d3_jc_2 import remap_colors_upscale
from src.d5_change_color_2 import remap_colors_pattern
from src.d6_change_neighbor import recolor_by_left_neighbor
from src.d4_color import PALETTE

RED, ORANGE, YELLOW, GREEN = 32, 33, 34, 35
COLORS = ("T", "CD", "BG")

# Hang chan: (cot chan/le cua x, mau x-2, mau x-1) -> mau cuoi
EVEN_ROW_RULE = {
    # cot chan                     x-1 = BG      x-1 = CD     x-1 = T
    **{(0, "BG", l): c for l, c in (("BG", ORANGE), ("CD", GREEN), ("T", ORANGE))},
    **{(0, "CD", l): c for l, c in (("BG", YELLOW), ("CD", RED),   ("T", GREEN))},
    **{(0, "T",  l): c for l, c in (("BG", ORANGE), ("CD", GREEN), ("T", ORANGE))},
    # cot le
    **{(1, "BG", l): c for l, c in (("BG", ORANGE), ("CD", ORANGE), ("T", GREEN))},
    **{(1, "CD", l): c for l, c in (("BG", ORANGE), ("CD", ORANGE), ("T", RED))},
    **{(1, "T",  l): c for l, c in (("BG", YELLOW), ("CD", GREEN),  ("T", RED))},
}

KEY = {0: "CD", 1: "T"}   # mau khoa theo cot chan/le


def odd_row_color(px, left, cur):
    a, b = cur == KEY[px], left == KEY[px]
    if a:
        return ORANGE if b else GREEN
    return YELLOW if b else RED


def baobien_eat_1012(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                     output_path="output_18/result.png", work_dir="output_18",
                     wrap=True, fix_first_col=True):
    os.makedirs(work_dir, exist_ok=True)
    P = PALETTE

    # Buoc 1: ma ban dau. code0[(hang chan/le, cot chan/le, mau)]
    code0 = {}
    n = 2
    for py in (0, 1):
        for px in (0, 1):
            for col in COLORS:
                code0[(py, px, col)] = n
                n += 1
    src = {"T": T_SRC, "CD": CD_SRC, "BG": BACKGROUND_SRC}
    PATTERN_MAP_1 = {
        src[col]: [[code0[(0, 0, col)], code0[(0, 1, col)]],
                   [code0[(1, 0, col)], code0[(1, 1, col)]]]
        for col in COLORS
    }
    remap_colors_pattern(image_path, f"{work_dir}/image_step1.png", pattern_map=PATTERN_MAP_1)

    # Buoc 2: lan 1
    #   hang chan: pixel q -> ma trung gian code1[(cot chan/le q, mau q-1, mau q)]
    code1 = {}
    n = 14
    for px in (0, 1):
        for l in COLORS:
            for c in COLORS:
                code1[(px, l, c)] = n
                n += 1
    NEIGHBOR_MAP_1 = {}
    for px in (0, 1):
        for l in COLORS:
            for c in COLORS:
                left0, cur0 = code0[(0, 1 - px, l)], code0[(0, px, c)]
                NEIGHBOR_MAP_1[(P[left0], P[cur0])] = P[code1[(px, l, c)]]
                left1, cur1 = code0[(1, 1 - px, l)], code0[(1, px, c)]
                NEIGHBOR_MAP_1[(P[left1], P[cur1])] = P[odd_row_color(px, l, c)]
    recolor_by_left_neighbor(f"{work_dir}/image_step1.png", f"{work_dir}/image_neighbor_1.png",
                             neighbor_map=NEIGHBOR_MAP_1, wrap=wrap)

    # Buoc 3: lan 2 (hang chan): ma cua x-1 = (x-2, x-1) -> mau cuoi cua x
    NEIGHBOR_MAP_2 = {}
    for px in (0, 1):                     # cot chan/le cua x
        for l2 in COLORS:
            for l in COLORS:
                out = P[EVEN_ROW_RULE[(px, l2, l)]]
                for c in COLORS:
                    NEIGHBOR_MAP_2[(P[code1[(1 - px, l2, l)]], P[code1[(px, l, c)]])] = out
    recolor_by_left_neighbor(f"{work_dir}/image_neighbor_1.png", f"{work_dir}/image_eat.png",
                             neighbor_map=NEIGHBOR_MAP_2, wrap=wrap)

    # Buoc 4: cot 0 (bien trai): pixel nguon la CD -> hang chan xanh la, hang le do
    if fix_first_col:
        src_px = Image.open(image_path).convert("RGB").load()
        eat = Image.open(f"{work_dir}/image_eat.png").convert("RGB")
        px_eat = eat.load()
        for y in range(eat.height):
            if src_px[0, y] == CD_SRC:
                px_eat[0, y] = P[GREEN] if y % 2 == 0 else P[RED]
        eat.save(f"{work_dir}/image_eat.png")

    # Buoc 5: doi sang do/trang, moi pixel -> khoi 2x1 (0 = trang, 1 = do)
    PATTERN_MAP_5 = {
        P[GREEN]:  [[1], [1]],
        P[ORANGE]: [[1], [0]],
        P[RED]:    [[0], [1]],
        P[YELLOW]: [[0], [0]],
    }
    remap_colors_upscale(f"{work_dir}/image_eat.png", output_path, pattern_map=PATTERN_MAP_5)
    return output_path


if __name__ == "__main__":
    baobien_eat_1012(
        T_SRC=(255, 255, 255),
        CD_SRC=(48, 48, 48),
        BACKGROUND_SRC=(202, 202, 202),
        image_path="test/JC代碼1110-1112/X64012QA包邊圖檔.png",
        output_path="output_18/X64012QA包邊圖檔.png",
        work_dir="output_18",
    )
