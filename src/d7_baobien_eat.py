import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # cho phep chay truc tiep file
from src.d3_jc_2 import remap_colors_upscale
from src.d5_change_color_2 import remap_colors_pattern
from src.d6_change_neighbor import recolor_by_left_neighbor
from src.d4_color import PALETTE


def baobien_eat(B_SRC, R_SRC, W_SRC, image_path,
                output_path="output_7/result.png", work_dir="output_7", wrap=False):
    """Chuyen anh bao bien (3 mau: xanh B, do R, trang W) sang anh EAT cung kich thuoc.

    Quy luat (x, y tinh tu 0):
      - Cot chan : pixel "sang" neu chinh no la B hoac pixel ben trai la B.
      - Cot le   : pixel "sang" neu chinh no la R hoac pixel ben trai la R.
      - Pixel sang: hang chan -> PALETTE[34] (vang), hang le -> PALETTE[33] (cam).
      - Pixel khong sang -> PALETTE[32] (nen).
    """
    os.makedirs(work_dir, exist_ok=True)

    # Buoc 1: danh dau mau goc + cot chan/le.
    #   B -> 3 (cot chan) / 4 (cot le)
    #   R -> 5 (cot chan) / 6 (cot le)
    #   W -> 7 (cot chan) / 8 (cot le)
    PATTERN_MAP_1 = {
        B_SRC: [[3, 4]],
        R_SRC: [[5, 6]],
        W_SRC: [[7, 8]],
    }
    remap_colors_pattern(image_path, f"{work_dir}/image_step1.png", pattern_map=PATTERN_MAP_1)

    # Buoc 2: pixel phu thuoc hang xom ben trai -> doi thanh 11 (sang).
    #   cot le  (4 B, 8 W) sang neu ben trai la R cot chan (5)
    #   cot chan (5 R, 7 W) sang neu ben trai la B cot le (4)
    NEIGHBOR_MAP = {
        (PALETTE[5], PALETTE[4]): PALETTE[11],
        (PALETTE[5], PALETTE[8]): PALETTE[11],
        (PALETTE[4], PALETTE[5]): PALETTE[11],
        (PALETTE[4], PALETTE[7]): PALETTE[11],
    }
    recolor_by_left_neighbor(f"{work_dir}/image_step1.png", f"{work_dir}/image_neighbor.png", neighbor_map=NEIGHBOR_MAP, wrap=wrap)

    # Buoc 3: sang (3 B chan, 6 R le, 11) -> vang/cam theo hang; con lai -> nen.
    LIT = [[34], [33]]
    PATTERN_MAP_2 = {
        PALETTE[3]: LIT,
        PALETTE[6]: LIT,
        PALETTE[11]: LIT,
        PALETTE[4]: [[32]],
        PALETTE[5]: [[32]],
        PALETTE[7]: [[32]],
        PALETTE[8]: [[32]],
    }
    remap_colors_pattern(f"{work_dir}/image_neighbor.png", f"{work_dir}/image_eat.png", pattern_map=PATTERN_MAP_2)

    # Buoc 4: upscale moi pixel thanh khoi 2x1 (gap doi chieu cao).
    #   mau 1 (32 nen) -> [1][1]
    #   mau 2 (33 cam) -> [0][1]
    #   mau 3 (34 vang)-> [1][0]
    PATTERN_MAP_3 = {
        PALETTE[32]: [[1], [1]],
        PALETTE[33]: [[0], [1]],
        PALETTE[34]: [[1], [0]],
    }
    remap_colors_upscale(f"{work_dir}/image_eat.png", output_path, pattern_map=PATTERN_MAP_3)


if __name__ == "__main__":
    baobien_eat(
        B_SRC=(16, 76, 210),
        R_SRC=(255, 0, 0),
        W_SRC=(255, 255, 255),
        image_path="test/E48212QA包邊圖檔.png",
        output_path="output_7/E48212QA包邊圖檔.png",
        work_dir="output_7",
    )
