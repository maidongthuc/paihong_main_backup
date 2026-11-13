"""Bao bien EAT 1001 kieu B: anh bao bien 3 mau (T, CD, nen) -> anh EAT 4 mau cung kich thuoc,
roi doi sang do/trang (cao gap doi).
Vi du buoc EAT: test/E48212QA包邊圖檔.png -> test/E48212QAsseddd.png

Giong src/d10_baobien_eat_1001.py, chi khac bang mau ket qua.

Quy luat (x, y tinh tu 0, anh lap vong ngang):
  Mau "khoa" K theo cot:  cot chan -> CD,  cot le -> T.

  Hang le (y % 2 = 1): xet pixel trai (x-1) va chinh pixel (x), so voi K cua cot x
      trai = K, x = K   -> 32 (do)
      trai = K, x != K  -> 35 (xanh la)
      trai != K         -> 34 (vang)

  Hang chan (y % 2 = 0): chi xet x-2, so voi K cua cot x
      x-2 = K   -> 33 (cam)
      x-2 != K  -> 34 (vang)

Pipeline:
  1. remap_colors_pattern: danh dau mau goc + hang chan/le + cot chan/le (12 ma).
  2. recolor_by_left_neighbor lan 1:
       hang le  -> ra thang mau cuoi
       hang chan-> ma trung gian ghi lai "x-1 la nguon cam" cho pixel ke ben phai
  3. recolor_by_left_neighbor lan 2 (chi hang chan): doc ma cua pixel ben trai -> mau cuoi.
  4. remap_colors_upscale: moi pixel -> 2 hang do/trang
       RED [0][1], ORANGE [1][0], YELLOW [1][1], GREEN [0][0]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # cho phep chay truc tiep file
from src.d3_jc_2 import remap_colors_upscale
from src.d5_change_color_2 import remap_colors_pattern
from src.d6_change_neighbor import recolor_by_left_neighbor
from src.d4_color import PALETTE

RED, ORANGE, YELLOW, GREEN = 32, 33, 34, 35


def baobien_eat_1001_b(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                       output_path="output_15/result.png", work_dir="output_15", wrap=True):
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

    NEIGHBOR_MAP_1 = {}

    # Hang le: K = CD (ma 10/11) o cot chan, K = T (ma 8/9) o cot le.
    def odd_row(cur_k, cur_codes, left_k, left_codes):
        for left in left_codes:
            for cur in cur_codes:
                a, b = cur == cur_k, left == left_k
                out = (RED if a else GREEN) if b else YELLOW
                NEIGHBOR_MAP_1[(P[left], P[cur])] = P[out]
    odd_row(10, (8, 10, 12), 11, (9, 11, 13))   # x chan: K = CD
    odd_row(9, (9, 11, 13), 8, (8, 10, 12))     # x le  : K = T

    # Hang chan, lan 1: pixel q -> ma trung gian (q chan: 14/15, q le: 20/21)
    #   f1 = pixel trai (q-1) la nguon cam cho q+1 (K cua q+1, cung chan/le voi q-1)
    #   q chan -> q+1 le,   K = T : f1 = (q-1 la T, ma 3)
    #   q le   -> q+1 chan, K = CD: f1 = (q-1 la CD, ma 4)
    def even_row(cur_codes, left_codes, left_src, base):
        for left in left_codes:
            for cur in cur_codes:
                NEIGHBOR_MAP_1[(P[left], P[cur])] = P[base + (left == left_src)]
    even_row((2, 4, 6), (3, 5, 7), 3, 14)    # q chan
    even_row((3, 5, 7), (2, 4, 6), 4, 20)    # q le

    recolor_by_left_neighbor(f"{work_dir}/image_step1.png", f"{work_dir}/image_neighbor_1.png",
                             neighbor_map=NEIGHBOR_MAP_1, wrap=wrap)

    # Hang chan, lan 2: mau cuoi cua x lay tu ma cua pixel trai (x-1): f1 -> cam, khong -> vang
    NEIGHBOR_MAP_2 = {}
    for left_base, cur_base in ((14, 20), (20, 14)):
        for f1 in (0, 1):
            for cf in (0, 1):
                NEIGHBOR_MAP_2[(P[left_base + f1], P[cur_base + cf])] = P[ORANGE if f1 else YELLOW]

    recolor_by_left_neighbor(f"{work_dir}/image_neighbor_1.png", f"{work_dir}/image_eat.png",
                             neighbor_map=NEIGHBOR_MAP_2, wrap=wrap)

    # Buoc 4: doi sang do/trang, moi pixel -> khoi 2x1 (0 = trang, 1 = do)
    PATTERN_MAP_4 = {
        P[RED]:    [[0], [1]],
        P[ORANGE]: [[1], [0]],
        P[YELLOW]: [[1], [1]],
        P[GREEN]:  [[0], [0]],
    }
    remap_colors_upscale(f"{work_dir}/image_eat.png", output_path, pattern_map=PATTERN_MAP_4)
    return output_path


if __name__ == "__main__":
    baobien_eat_1001_b(
        T_SRC=(255, 255, 255),
        CD_SRC=(48, 48, 48),
        BACKGROUND_SRC=(202, 202, 202),
        image_path="test/E48212QA包邊圖檔.png",
        output_path="output_15/E48212QA包邊圖檔.png",
        work_dir="output_15",
    )
