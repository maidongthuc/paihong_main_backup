from PIL import Image
import numpy as np
from src.d4_color import PALETTE


def remap_colors_upscale(input_path, output_path, pattern_map):
    img = Image.open(input_path).convert("RGB")
    src = np.asarray(img)
    h, w = src.shape[:2]

    # kich thuoc khoi = kich thuoc pattern (lay tu pattern dau tien)
    any_pat = next(iter(pattern_map.values()))
    ph = len(any_pat)        # so hang cua khoi
    pw = len(any_pat[0])     # so cot cua khoi

    out = np.zeros((h * ph, w * pw, 3), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            color = tuple(int(v) for v in src[y, x])
            block = out[y * ph:y * ph + ph, x * pw:x * pw + pw]

            if color in pattern_map:
                pat = pattern_map[color]
                for j in range(ph):
                    for i in range(pw):
                        block[j, i] = PALETTE[pat[j][i]]
            else:
                block[:, :] = color   # mau khac -> fill nguyen khoi

    Image.fromarray(out).save(output_path)
    print(f"Da doi mau (khoi {ph}x{pw}, output {w*pw}x{h*ph}) -> {output_path}")
