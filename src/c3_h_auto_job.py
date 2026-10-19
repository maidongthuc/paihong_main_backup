"""
Doi mau: moi pixel goc -> mot KHOI pixel (1x2, 2x2, ... tuy pattern).
=> Anh output PHONG TO theo kich thuoc pattern:
   - pattern 1x2 (1 hang, 2 cot) -> rong gap 2, cao giu nguyen  (w*2 x h)
   - pattern 2x2 (2 hang, 2 cot) -> rong gap 2, cao gap 2        (w*2 x h*2)

Cac mau KHONG co trong bang -> phong nguyen khoi cung mau do.
Truyen vao: input_path, output_path.
"""

from PIL import Image
import numpy as np

# Y nghia cac ky hieu trong pattern
SYMBOL_COLORS = {
    0: (255, 255, 255),   # trang
    1: (255, 0, 0),       # do
}

# Bang anh xa: mau goc (r,g,b) -> pattern (ma tran ky hieu)
PATTERN_MAP = {
    # 1x2: 1 hang, 2 cot
    (255, 0, 0): [[0], [1]],
    (255, 255, 255): [[1], [0]],
    (0, 255, 0): [[1], [1]],
    (0, 0, 255): [[0], [0]],

    # 2x2: 2 hang, 2 cot (bo comment de dung)
    # (51, 255, 51): [[0, 1],
    #                 [1, 0]],
}

PATTERN_MAP_2 = {
    # 2x2: 2 hang, 2 cot
    (255, 0, 0): [[0, 1],
                  [0, 1],
                  [1, 1],
                  [1, 1],
                  [1, 1],
                  [1, 1],
                  [1, 1],
                  [1, 1]],

    (0, 255, 0): [[1, 1],
                [1, 1],
                [1, 1],
                [1, 1],
                [1, 1],
                [1, 1],
                [1, 1],
                [1, 1]],

    (255, 255, 255): [[1, 1],
                [1, 1],
                [1, 1],
                [1, 1],
                [0, 1],
                [0, 1],
                [1, 1],
                [1, 1]],

    (0, 0, 255): [[0, 1],
                [0, 1],
                [1, 1],
                [1, 1],
                [0, 1],
                [0, 1],
                [1, 1],
                [1, 1]],
}


def remap_colors_upscale(input_path, output_path):
    img = Image.open(input_path).convert("RGB")
    src = np.asarray(img)
    h, w = src.shape[:2]

    # kich thuoc khoi = kich thuoc pattern (lay tu pattern dau tien)
    any_pat = next(iter(PATTERN_MAP.values()))
    ph = len(any_pat)        # so hang cua khoi
    pw = len(any_pat[0])     # so cot cua khoi

    out = np.zeros((h * ph, w * pw, 3), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            color = tuple(int(v) for v in src[y, x])
            block = out[y * ph:y * ph + ph, x * pw:x * pw + pw]

            if color in PATTERN_MAP:
                pat = PATTERN_MAP[color]
                for j in range(ph):
                    for i in range(pw):
                        block[j, i] = SYMBOL_COLORS[pat[j][i]]
            else:
                block[:, :] = color   # mau khac -> fill nguyen khoi

    Image.fromarray(out).save(output_path)
    print(f"Da doi mau (khoi {ph}x{pw}, output {w*pw}x{h*ph}) -> {output_path}")

def remap_colors_upscale_2d(input_path, output_path):
    img = Image.open(input_path).convert("RGB")
    src = np.asarray(img)
    h, w = src.shape[:2]

    # kich thuoc khoi = kich thuoc pattern (lay tu pattern dau tien)
    any_pat = next(iter(PATTERN_MAP_2.values()))
    ph = len(any_pat)        # so hang cua khoi
    pw = len(any_pat[0])     # so cot cua khoi

    out = np.zeros((h * ph, w * pw, 3), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            color = tuple(int(v) for v in src[y, x])
            block = out[y * ph:y * ph + ph, x * pw:x * pw + pw]

            if color in PATTERN_MAP_2:
                pat = PATTERN_MAP_2[color]
                for j in range(ph):
                    for i in range(pw):
                        block[j, i] = SYMBOL_COLORS[pat[j][i]]
            else:
                block[:, :] = color

    out = np.fliplr(out)   # lat trai-phai (mirror ngang) truoc

    # Sau khi flip: cac hang ngang co chi so % 8 == 0 hoac == 1 (0,1, 8,9, 16,17, ...):
    #   dich sang phai 2 pixel; pixel tran khoi bien phai -> cuon ve bien trai
    out_h = out.shape[0]
    rows = [r for r in range(out_h) if r % 8 == 0 or r % 8 == 1]
    out[rows] = np.roll(out[rows], 2, axis=1)

    Image.fromarray(out).save(output_path)
    print(f"Da doi mau (khoi {ph}x{pw}, output {w*pw}x{h*ph}, shift rows, flip L-R) -> {output_path}")