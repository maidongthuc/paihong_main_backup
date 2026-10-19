from PIL import Image
from src.d4_color import PALETTE

def remap_colors_pattern(input_path, output_path, pattern_map):
    img = Image.open(input_path).convert("RGB")
    px = img.load()
    w, h = img.size

    for y in range(h):
        for x in range(w):
            c = px[x, y]
            if c in pattern_map:
                pat = pattern_map[c]
                ph = len(pat)                 # chieu cao pattern
                pw = len(pat[0])              # chieu rong pattern
                sym = pat[y % ph][x % pw]     # lap pattern theo toa do (moi kich thuoc)
                px[x, y] = PALETTE[sym]

    img.save(output_path)