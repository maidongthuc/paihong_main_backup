"""Bao bien EAT 1001 kieu C: anh bao bien 3 mau (T, CD, nen) -> anh EAT 4 mau cung kich thuoc,
roi doi sang do/trang (cao gap doi).
Vi du buoc EAT: test/E48212QA包邊圖檔.png -> test/E48212QA_1_2_4_5.png
Ket qua do/trang = hang 1-2 cua test/E48212QA EAT JC代碼1010-0101.png (ban moi)
               (test/E48212QA EAT JC代碼1010-0101_cols_odd_rows_1_2.png)

Quy luat (x, y tinh tu 0, anh lap vong ngang). Chi xet pixel trai (x-1) va pixel x:
  Mau "khoa" K theo cot:  cot chan -> CD,  cot le -> T.

      x = K                 -> 32 (do)
      x != K, trai = K      -> 34 (vang)
      x != K, trai != K     -> y chan: 35 (xanh la),  y le: 33 (cam)

Pipeline:
  1. remap_colors_pattern: danh dau mau goc + hang chan/le + cot chan/le (12 ma).
  2. recolor_by_left_neighbor: (ma trai, ma x) -> mau cuoi (1 lan la du).
  3. remap_colors_upscale: moi pixel -> 2 hang do/trang
       GREEN [1][0], RED [1][1], ORANGE [0][1], YELLOW [0][0]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # cho phep chay truc tiep file
from src.d3_jc_2 import remap_colors_upscale
from src.d5_change_color_2 import remap_colors_pattern
from src.d6_change_neighbor import recolor_by_left_neighbor
from src.d4_color import PALETTE

RED, ORANGE, YELLOW, GREEN = 32, 33, 34, 35


def baobien_eat_1001_c(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                       output_path="output_19/result.png", work_dir="output_19", wrap=True):
    os.makedirs(work_dir, exist_ok=True)
    P = PALETTE

    # Buoc 1: ma = (mau goc, hang chan/le, cot chan/le)
    #            hang chan [cot chan, cot le]   hang le [cot chan, cot le]
    #   T  :        [2, 3]                          [8, 9]
    #   CD :        [4, 5]                          [10, 11]
    #   nen:        [6, 7]                          [12, 13]
    PATTERN_MAP_1 = {
        T_SRC:          [[2, 3], [8, 9]],
        CD_SRC:         [[4, 5], [10, 11]],
        BACKGROUND_SRC: [[6, 7], [12, 13]],
    }
    remap_colors_pattern(image_path, f"{work_dir}/image_step1.png", pattern_map=PATTERN_MAP_1)

    # Buoc 2: (trai, x) -> mau cuoi
    #   (base hang, ma T, ma CD, ma nen) cho cot chan / cot le
    NEIGHBOR_MAP = {}

    def row(even_cols, odd_cols, other):
        # even_cols / odd_cols: (T, CD, nen) cua cot chan / cot le trong hang nay
        for x_codes, left_codes, x_k, left_k in (
            (even_cols, odd_cols, even_cols[1], odd_cols[1]),   # x chan: K = CD
            (odd_cols, even_cols, odd_cols[0], even_cols[0]),   # x le  : K = T
        ):
            for left in left_codes:
                for cur in x_codes:
                    if cur == x_k:
                        out = RED
                    elif left == left_k:
                        out = YELLOW
                    else:
                        out = other
                    NEIGHBOR_MAP[(P[left], P[cur])] = P[out]

    row((2, 4, 6), (3, 5, 7), GREEN)        # hang chan (y % 2 = 0)
    row((8, 10, 12), (9, 11, 13), ORANGE)   # hang le   (y % 2 = 1)

    recolor_by_left_neighbor(f"{work_dir}/image_step1.png", f"{work_dir}/image_eat.png",
                             neighbor_map=NEIGHBOR_MAP, wrap=wrap)

    # Buoc 3: doi sang do/trang, moi pixel -> khoi 2x1 (0 = trang, 1 = do)
    PATTERN_MAP_3 = {
        P[GREEN]:  [[1], [0]],
        P[RED]:    [[1], [1]],
        P[ORANGE]: [[0], [1]],
        P[YELLOW]: [[0], [0]],
    }
    remap_colors_upscale(f"{work_dir}/image_eat.png", output_path, pattern_map=PATTERN_MAP_3)
    return output_path


if __name__ == "__main__":
    baobien_eat_1001_c(
        T_SRC=(255, 255, 255),
        CD_SRC=(48, 48, 48),
        BACKGROUND_SRC=(202, 202, 202),
        image_path="test/E48212QA包邊圖檔.png",
        output_path="output_19/E48212QA包邊圖檔.png",
        work_dir="output_19",
    )
