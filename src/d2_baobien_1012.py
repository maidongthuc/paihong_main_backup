import os
from src.d3_jc_2 import remap_colors_upscale
from src.d5_change_color_2 import remap_colors_pattern
from src.d6_change_neighbor import recolor_by_left_neighbor, recolor_by_right_neighbor
from src.d4_color import PALETTE

# T_SRC = (255, 0, 0)
# CD_SRC = (255, 255, 101)
# BACKGROUND_SRC = (48, 48, 48)

# PATTERN_MAP_1 = {
#     T_SRC: [[2], [2]],
#     CD_SRC: [[6], [6]],
#     BACKGROUND_SRC: [[18], [18]],
# }
# remap_colors_upscale("image_original.png", "image_stretched.png", pattern_map=PATTERN_MAP_1)

# Buoc doi mau lan 3 co 2 phien ban (chi khac nhau o bang nay):
#   A: ma don 10-12            (khop mau 99RF0294-1 EAT-JC代碼10-12)
#   B: phan 1012 trong ma 8 so (1011-1211, 1110-1112; khop mau E490055N, X64012QA, X75612QA)
NEIGHBOR_MAP_3_A = {
    (PALETTE[20], PALETTE[18]): PALETTE[22],
    (PALETTE[20], PALETTE[21]): PALETTE[22],
    (PALETTE[20], PALETTE[16]): PALETTE[23],
    (PALETTE[20], PALETTE[14]): PALETTE[23],

    (PALETTE[21], PALETTE[18]): PALETTE[22],
    (PALETTE[21], PALETTE[20]): PALETTE[22],
    (PALETTE[21], PALETTE[15]): PALETTE[23],
    (PALETTE[21], PALETTE[13]): PALETTE[23],
}

NEIGHBOR_MAP_3_B = {
    (PALETTE[20], PALETTE[18]): PALETTE[22],
    (PALETTE[20], PALETTE[21]): PALETTE[24],   # khac A: 22 -> 24
    (PALETTE[20], PALETTE[16]): PALETTE[23],
    (PALETTE[20], PALETTE[14]): PALETTE[23],

    (PALETTE[21], PALETTE[18]): PALETTE[22],
    (PALETTE[21], PALETTE[20]): PALETTE[24],   # khac A: 22 -> 24
    (PALETTE[21], PALETTE[15]): PALETTE[23],
    (PALETTE[21], PALETTE[13]): PALETTE[23],

    (PALETTE[15], PALETTE[16]): PALETTE[23],   # them so voi A
    (PALETTE[15], PALETTE[14]): PALETTE[23],   # them so voi A
}


def baobien_10_12(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                  output_path="output_4/result.png", work_dir="output_5", wrap=False):
    """Ma don 10-12 (bang NEIGHBOR_MAP_3_A)."""
    return _baobien_10_12(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                          output_path, work_dir, wrap, variant_b=False)


def baobien_10_12_b(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                    output_path="output_4/result.png", work_dir="output_5", wrap=False):
    """Phan 1012 trong ma 8 so 1011-1211 / 1110-1112 (bang NEIGHBOR_MAP_3_B)."""
    return _baobien_10_12(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                          output_path, work_dir, wrap, variant_b=True)


def _baobien_10_12(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                   output_path, work_dir, wrap, variant_b):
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

        # PALETTE[2]: [[5, 6], [18, 18]],
        # PALETTE[6]: [[9, 10], [18, 18]],

        # PALETTE[18]: [[0, 1], [0, 1]],
    }

    # PATTERN_MAP_2 = {
    #     PALETTE[2]: [[5, 6], [18, 18]],
    #     PALETTE[6]: [[9, 10], [18, 18]],
    #     # PALETTE[18]: [[0, 1], [0, 1]],
    # }

    # PATTERN_MAP_2 = {
    #     PALETTE[2]: [[18, 18], [3, 4]],
    #     PALETTE[6]: [[18, 18], [7, 8]],
    #     # PALETTE[18]: [[0, 1], [0, 1]],
    # }

    remap_colors_pattern(f"{work_dir}/image_stretched.png", f"{work_dir}/image_stretched_2.png", pattern_map=PATTERN_MAP_2)

    NEIGHBOR_MAP = {
        (PALETTE[3], PALETTE[4]): PALETTE[11],
        (PALETTE[3], PALETTE[8]): PALETTE[12],
        (PALETTE[3], PALETTE[18]): PALETTE[12],

        (PALETTE[8], PALETTE[3]): PALETTE[12],
        (PALETTE[8], PALETTE[7]): PALETTE[11],
        (PALETTE[8], PALETTE[18]): PALETTE[12],

        (PALETTE[5], PALETTE[6]): PALETTE[14],
        (PALETTE[5], PALETTE[10]): PALETTE[16],
        (PALETTE[5], PALETTE[18]): PALETTE[16],

        (PALETTE[10], PALETTE[5]): PALETTE[15],
        (PALETTE[10], PALETTE[9]): PALETTE[13],
        (PALETTE[10], PALETTE[18]): PALETTE[15],
    }

    recolor_by_left_neighbor(f"{work_dir}/image_stretched_2.png", f"{work_dir}/image_neighbor.png", neighbor_map=NEIGHBOR_MAP, wrap=wrap)

    PATTERN_MAP_3 = {
        PALETTE[3]: [[18]],
        PALETTE[8]: [[18]],
        PALETTE[5]: [[18]],
        PALETTE[10]: [[18]],
    }

    remap_colors_pattern(f"{work_dir}/image_neighbor.png", f"{work_dir}/image_stretched_3.png", pattern_map=PATTERN_MAP_3)

    NEIGHBOR_MAP_2 = {
        (PALETTE[6], PALETTE[9]): PALETTE[20],
        (PALETTE[6], PALETTE[13]): PALETTE[20],
        (PALETTE[6], PALETTE[15]): PALETTE[20],
        (PALETTE[6], PALETTE[18]): PALETTE[20],

        (PALETTE[14], PALETTE[9]): PALETTE[20],
        (PALETTE[14], PALETTE[13]): PALETTE[20],
        (PALETTE[14], PALETTE[15]): PALETTE[20],
        (PALETTE[14], PALETTE[18]): PALETTE[20],

        (PALETTE[9], PALETTE[6]): PALETTE[21],
        (PALETTE[9], PALETTE[14]): PALETTE[21],
        (PALETTE[9], PALETTE[16]): PALETTE[21],
        (PALETTE[9], PALETTE[18]): PALETTE[21],

        (PALETTE[13], PALETTE[6]): PALETTE[21],
        (PALETTE[13], PALETTE[14]): PALETTE[21],
        (PALETTE[13], PALETTE[16]): PALETTE[21],
        (PALETTE[13], PALETTE[18]): PALETTE[21],
    }

    recolor_by_left_neighbor(f"{work_dir}/image_stretched_3.png", f"{work_dir}/image_neighbor_2.png", neighbor_map=NEIGHBOR_MAP_2, wrap=wrap)

    PATTERN_MAP_4 = {
        PALETTE[6]: [[18]],
        PALETTE[9]: [[18]],
    }

    remap_colors_pattern(f"{work_dir}/image_neighbor_2.png", f"{work_dir}/image_stretched_4.png", pattern_map=PATTERN_MAP_4)

    NEIGHBOR_MAP_3 = NEIGHBOR_MAP_3_B if variant_b else NEIGHBOR_MAP_3_A

    recolor_by_left_neighbor(f"{work_dir}/image_stretched_4.png", f"{work_dir}/image_neighbor_3.png", neighbor_map=NEIGHBOR_MAP_3, wrap=wrap)


    PATTERN_MAP_5 = {
        PALETTE[14]: [[24]],
        PALETTE[13]: [[24]],
        PALETTE[16]: [[24]],
        PALETTE[15]: [[24]],
        PALETTE[20]: [[18]],
        PALETTE[21]: [[18]],

    }

    remap_colors_pattern(f"{work_dir}/image_neighbor_3.png", f"{work_dir}/image_stretched_5.png", pattern_map=PATTERN_MAP_5)


    PATTERN_MAP_6 = {
        PALETTE[4]: [[1], [1]],
        PALETTE[7]: [[1], [1]],
        PALETTE[11]: [[1], [0]],
        PALETTE[12]: [[0], [0]],

        PALETTE[22]: [[0], [0]],
        PALETTE[23]: [[0], [1]],
        PALETTE[24]: [[1], [1]],
    }

    remap_colors_upscale(f"{work_dir}/image_stretched_5.png", f"{work_dir}/image_upscaled.png", pattern_map=PATTERN_MAP_6)

    PATTERN_MAP_7 = {
        PALETTE[18]: [[1], [0], [0], [1]],
    }

    remap_colors_pattern(f"{work_dir}/image_upscaled.png", output_path, pattern_map=PATTERN_MAP_7)


def baobien_10_12_back(T_SRC, CD_SRC, BACKGROUND_SRC, image_path,
                       output_path="output_4/result.png", work_dir="output_5"):
    """Giong baobien_10_12 nhung cac buoc doi mau theo hang xom NHIN BEN TRAI."""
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
        PALETTE[6]: [[9, 10], [7, 8]],
        # PALETTE[18]: [[0, 1], [0, 1]],
    }

    # PATTERN_MAP_2 = {
    #     PALETTE[2]: [[5, 6], [18, 18]],
    #     PALETTE[6]: [[9, 10], [18, 18]],
    #     # PALETTE[18]: [[0, 1], [0, 1]],
    # }

    # PATTERN_MAP_2 = {
    #     PALETTE[2]: [[18, 18], [3, 4]],
    #     PALETTE[6]: [[18, 18], [7, 8]],
    #     # PALETTE[18]: [[0, 1], [0, 1]],
    # }

    remap_colors_pattern(f"{work_dir}/image_stretched.png", f"{work_dir}/image_stretched_2.png", pattern_map=PATTERN_MAP_2)

    NEIGHBOR_MAP = {
        (PALETTE[3], PALETTE[4]): PALETTE[11],
        (PALETTE[3], PALETTE[8]): PALETTE[12],
        (PALETTE[3], PALETTE[18]): PALETTE[12],

        (PALETTE[8], PALETTE[3]): PALETTE[12],
        (PALETTE[8], PALETTE[7]): PALETTE[11],
        (PALETTE[8], PALETTE[18]): PALETTE[12],

        (PALETTE[5], PALETTE[6]): PALETTE[14],
        (PALETTE[5], PALETTE[10]): PALETTE[16],
        (PALETTE[5], PALETTE[18]): PALETTE[16],

        (PALETTE[10], PALETTE[5]): PALETTE[15],
        (PALETTE[10], PALETTE[9]): PALETTE[13],
        (PALETTE[10], PALETTE[18]): PALETTE[15],
    }

    recolor_by_right_neighbor(f"{work_dir}/image_stretched_2.png", f"{work_dir}/image_neighbor.png", neighbor_map=NEIGHBOR_MAP)

    PATTERN_MAP_3 = {
        PALETTE[3]: [[18]],
        PALETTE[8]: [[18]],
        PALETTE[5]: [[18]],
        PALETTE[10]: [[18]],
    }

    remap_colors_pattern(f"{work_dir}/image_neighbor.png", f"{work_dir}/image_stretched_3.png", pattern_map=PATTERN_MAP_3)

    NEIGHBOR_MAP_2 = {
        (PALETTE[6], PALETTE[9]): PALETTE[20],
        (PALETTE[6], PALETTE[13]): PALETTE[20],
        (PALETTE[6], PALETTE[15]): PALETTE[20],
        (PALETTE[6], PALETTE[18]): PALETTE[20],

        (PALETTE[14], PALETTE[9]): PALETTE[20],
        (PALETTE[14], PALETTE[13]): PALETTE[20],
        (PALETTE[14], PALETTE[15]): PALETTE[20],
        (PALETTE[14], PALETTE[18]): PALETTE[20],

        (PALETTE[9], PALETTE[6]): PALETTE[21],
        (PALETTE[9], PALETTE[14]): PALETTE[21],
        (PALETTE[9], PALETTE[16]): PALETTE[21],
        (PALETTE[9], PALETTE[18]): PALETTE[21],

        (PALETTE[13], PALETTE[6]): PALETTE[21],
        (PALETTE[13], PALETTE[14]): PALETTE[21],
        (PALETTE[13], PALETTE[16]): PALETTE[21],
        (PALETTE[13], PALETTE[18]): PALETTE[21],
    }

    recolor_by_right_neighbor(f"{work_dir}/image_stretched_3.png", f"{work_dir}/image_neighbor_2.png", neighbor_map=NEIGHBOR_MAP_2)

    PATTERN_MAP_4 = {
        PALETTE[6]: [[18]],
        PALETTE[9]: [[18]],
    }

    remap_colors_pattern(f"{work_dir}/image_neighbor_2.png", f"{work_dir}/image_stretched_4.png", pattern_map=PATTERN_MAP_4)

    NEIGHBOR_MAP_3 = {
        (PALETTE[20], PALETTE[18]): PALETTE[22],
        (PALETTE[20], PALETTE[21]): PALETTE[22],
        (PALETTE[20], PALETTE[16]): PALETTE[23],
        (PALETTE[20], PALETTE[14]): PALETTE[23],

        (PALETTE[21], PALETTE[18]): PALETTE[22],
        (PALETTE[21], PALETTE[20]): PALETTE[22],
        (PALETTE[21], PALETTE[15]): PALETTE[23],
        (PALETTE[21], PALETTE[13]): PALETTE[23],
    }

    recolor_by_right_neighbor(f"{work_dir}/image_stretched_4.png", f"{work_dir}/image_neighbor_3.png", neighbor_map=NEIGHBOR_MAP_3)


    PATTERN_MAP_5 = {
        PALETTE[14]: [[24]],
        PALETTE[13]: [[24]],
        PALETTE[16]: [[24]],
        PALETTE[15]: [[24]],
        PALETTE[20]: [[18]],
        PALETTE[21]: [[18]],

    }

    remap_colors_pattern(f"{work_dir}/image_neighbor_3.png", f"{work_dir}/image_stretched_5.png", pattern_map=PATTERN_MAP_5)


    PATTERN_MAP_6 = {
        PALETTE[4]: [[1], [1]],
        PALETTE[7]: [[1], [1]],
        PALETTE[11]: [[0], [1]],
        PALETTE[12]: [[0], [0]],

        PALETTE[22]: [[0], [0]],
        PALETTE[23]: [[1], [0]],
        PALETTE[24]: [[1], [1]],
    }

    remap_colors_upscale(f"{work_dir}/image_stretched_5.png", f"{work_dir}/image_upscaled.png", pattern_map=PATTERN_MAP_6)

    PATTERN_MAP_7 = {
        PALETTE[18]: [[0], [1], [1], [0]],
    }

    remap_colors_pattern(f"{work_dir}/image_upscaled.png", output_path, pattern_map=PATTERN_MAP_7)
