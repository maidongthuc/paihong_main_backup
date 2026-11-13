import os
from src.d3_jc_2 import remap_colors_upscale
from src.d5_change_color_2 import remap_colors_pattern
from src.d6_change_neighbor import recolor_by_left_neighbor, recolor_by_right_neighbor
from src.d4_color import PALETTE

def baobien_10_01(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                  output_path="output_4/result.png", work_dir="output_5", wrap=False):
    """Bao bien 10-01: buoc doi mau theo hang xom NHIN BEN PHAI.

    wrap=True: cot 0 lay cot cuoi lam hang xom ben trai (anh lap vong ngang).
    """
    os.makedirs(work_dir, exist_ok=True)
    # PATTERN_MAP_1 = {
    #     T_SRC: [[2], [2]],
    #     CD_SRC: [[6], [6]],
    #     BACKGROUND_SRC: [[18], [18]],
    # }
    PATTERN_MAP_1 = {
        T_SRC: [[2]],
        CD_SRC: [[6]],
        BACKGROUND_SRC: [[18]],
    }
    remap_colors_upscale(image_path, f"{work_dir}/image_stretched.png", pattern_map=PATTERN_MAP_1)
    PATTERN_MAP_2 = {
        PALETTE[2]: [[5, 6], [3, 4]],
        # PALETTE[2]: [[6, 5], [4, 3]],

        PALETTE[6]: [[9, 10], [7, 8]],
        # PALETTE[6]: [[10, 9], [8, 7]],
        # PALETTE[18]: [[0, 1], [0, 1]],
    }

    remap_colors_pattern(f"{work_dir}/image_stretched.png", f"{work_dir}/image_stretched_2.png", pattern_map=PATTERN_MAP_2)

    NEIGHBOR_MAP = {
        (PALETTE[3], PALETTE[4]): PALETTE[11],
        (PALETTE[3], PALETTE[8]): PALETTE[12],
        (PALETTE[3], PALETTE[18]): PALETTE[12],

        (PALETTE[8], PALETTE[3]): PALETTE[12],
        (PALETTE[8], PALETTE[7]): PALETTE[11],
        (PALETTE[8], PALETTE[18]): PALETTE[12],

        (PALETTE[5], PALETTE[6]): PALETTE[13],
        (PALETTE[5], PALETTE[10]): PALETTE[14],
        (PALETTE[5], PALETTE[18]): PALETTE[14],

        (PALETTE[10], PALETTE[5]): PALETTE[14],
        (PALETTE[10], PALETTE[9]): PALETTE[13],
        (PALETTE[10], PALETTE[18]): PALETTE[14],
    }

    recolor_by_left_neighbor(f"{work_dir}/image_stretched_2.png", f"{work_dir}/image_neighbor.png", neighbor_map=NEIGHBOR_MAP, wrap=wrap)

    PATTERN_MAP_3 = {
        PALETTE[3]: [[0], [1]],
        PALETTE[4]: [[1], [1]],
        PALETTE[5]: [[1], [0]],
        PALETTE[6]: [[1], [1]],
        PALETTE[7]: [[1], [1]],
        PALETTE[8]: [[0], [1]],
        PALETTE[9]: [[1], [1]],
        PALETTE[10]: [[1], [0]],

        PALETTE[11]: [[1], [0]],
        PALETTE[12]: [[0], [0]],
        PALETTE[13]: [[0], [1]],
        PALETTE[14]: [[0], [0]],
    }

    remap_colors_upscale(f"{work_dir}/image_neighbor.png", f"{work_dir}/image_upscaled.png", pattern_map=PATTERN_MAP_3)

    PATTERN_MAP_4 = {
        PALETTE[18]: [[1], [0], [0], [1]],
    }

    remap_colors_pattern(f"{work_dir}/image_upscaled.png", output_path, pattern_map=PATTERN_MAP_4)


def baobien_10_01_back(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                       output_path="output_4/result.png", work_dir="output_5"):
    """Giong baobien_10_01 nhung buoc doi mau theo hang xom NHIN BEN TRAI."""
    os.makedirs(work_dir, exist_ok=True)
    PATTERN_MAP_1 = {
        T_SRC: [[2]],
        CD_SRC: [[6]],
        BACKGROUND_SRC: [[18]],
    }
    remap_colors_upscale(image_path, f"{work_dir}/image_stretched.png", pattern_map=PATTERN_MAP_1)
    PATTERN_MAP_2 = {
        PALETTE[2]: [[5, 6], [3, 4]],
        PALETTE[6]: [[9, 10], [7, 8]],
        # PALETTE[18]: [[0, 1], [0, 1]],
    }

    remap_colors_pattern(f"{work_dir}/image_stretched.png", f"{work_dir}/image_stretched_2.png", pattern_map=PATTERN_MAP_2)

    NEIGHBOR_MAP = {
        (PALETTE[3], PALETTE[4]): PALETTE[11],
        (PALETTE[3], PALETTE[8]): PALETTE[12],
        (PALETTE[3], PALETTE[18]): PALETTE[12],

        (PALETTE[8], PALETTE[3]): PALETTE[12],
        (PALETTE[8], PALETTE[7]): PALETTE[11],
        (PALETTE[8], PALETTE[18]): PALETTE[12],

        (PALETTE[5], PALETTE[6]): PALETTE[13],
        (PALETTE[5], PALETTE[10]): PALETTE[14],
        (PALETTE[5], PALETTE[18]): PALETTE[14],

        (PALETTE[10], PALETTE[5]): PALETTE[14],
        (PALETTE[10], PALETTE[9]): PALETTE[13],
        (PALETTE[10], PALETTE[18]): PALETTE[14],
    }

    recolor_by_right_neighbor(f"{work_dir}/image_stretched_2.png", f"{work_dir}/image_neighbor.png", neighbor_map=NEIGHBOR_MAP)

    # PATTERN_MAP_3 = {
    #     PALETTE[3]: [[0], [1]],  1 0
    #     PALETTE[4]: [[1], [1]],  1 1
    #     PALETTE[5]: [[1], [0]],  0 1
    #     PALETTE[6]: [[1], [1]],  1 1
    #     PALETTE[7]: [[1], [1]],  1 1
    #     PALETTE[8]: [[0], [1]],  1 0
    #     PALETTE[9]: [[1], [1]],  1 1
    #     PALETTE[10]: [[1], [0]], 0 1

    #     PALETTE[11]: [[1], [0]], 0 1
    #     PALETTE[12]: [[0], [0]], 0 0
    #     PALETTE[13]: [[0], [1]], 1 0
    #     PALETTE[14]: [[0], [0]], 0 0
    # }

    PATTERN_MAP_3 = {
        PALETTE[3]: [[1], [0]], 
        PALETTE[4]: [[1], [1]],  
        PALETTE[5]: [[0], [1]],
        PALETTE[6]: [[1], [1]], 
        PALETTE[7]: [[1], [1]],  
        PALETTE[8]: [[1], [0]], 
        PALETTE[9]: [[1], [1]], 
        PALETTE[10]: [[0], [1]], 

        PALETTE[11]: [[0], [1]],
        PALETTE[12]: [[0], [0]], 
        PALETTE[13]: [[1], [0]], 
        PALETTE[14]: [[0], [0]], 
    }

    remap_colors_upscale(f"{work_dir}/image_neighbor.png", f"{work_dir}/image_upscaled.png", pattern_map=PATTERN_MAP_3)

    PATTERN_MAP_4 = {
        PALETTE[18]: [[0], [1], [1], [0]],
    }

    remap_colors_pattern(f"{work_dir}/image_upscaled.png", output_path, pattern_map=PATTERN_MAP_4)
