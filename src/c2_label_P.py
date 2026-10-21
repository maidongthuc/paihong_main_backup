"""Combine the logic of test_1 (id -> title glyphs) and test_2 (stamp titles
onto the main image) into a single function.

    apply_titles(id, image_main_path) -> saves & returns the main image with
    title_1 (the id title) and title_2 stamped on it.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# from test_3 import convert_image  # RGB -> 8-bit paletted conversion


def apply_titles(id, image_main_path, output_path=None):
    """Map an 8-character `id` onto the blue placeholders of title1.png, then
    stamp title_2 (top-right) and the resulting id-title (both sides) onto the
    main image, and draw two vertical guide lines 27px in from each edge.

    Args:
        id: 8-character string to render into the title.
        image_main_path: path to the main image to stamp onto (e.g. images/P_1.png).
        output_path: optional output path; defaults to images/<id>_titled.png.

    Returns:
        The edited PIL.Image (also saved to output_path).
    """
    # --- Config -----------------------------------------------------------
    BLUE_RGB = (36, 178, 255)   # color of the placeholder regions in title1
    REGION = 16                 # each blue region / glyph is 16x16
    TOLERANCE = 10              # per-channel tolerance when matching the blue
    LINE_MARGIN = 27            # vertical lines sit this many px from each edge

    title1_path = "output_2/title1.png"
    title2_path = "output_2/title_2.png"
    alpha_dir = Path("alphaB")

    # --- 1. Build the id-title (title_1) by filling title1's blue regions ---
    # alphaB only has uppercase glyphs (A-Z, 0-9) -> normalise the id.
    id = str(id).strip().upper()
    title =Image.open(title1_path).convert("RGB")
    arr = np.asarray(title)
    mask = np.all(np.abs(arr.astype(int) - np.array(BLUE_RGB)) <= TOLERANCE, axis=-1)

    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    regions = []
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                regions.append((x, y))
                visited[y:y + REGION, x:x + REGION] = True
    # Order the placeholders top-to-bottom, then left-to-right.
    regions.sort(key=lambda p: (round(p[1] / REGION), p[0]))

    for (x, y), ch in zip(regions, id):
        glyph_path = alpha_dir / f"{ch}.png"
        if not glyph_path.exists():
            continue  # skip characters without a glyph
        glyph = Image.open(glyph_path).convert("RGB")
        if glyph.size != (REGION, REGION):
            glyph = glyph.resize((REGION, REGION))
        title.paste(glyph, (x, y))

    # --- 2. Stamp title_2 + the id-title onto the main image --------------
    base = Image.open(image_main_path).convert("RGB")
    title2 = Image.open(title2_path).convert("RGB")

    bw, bh = base.size
    t2w, t2h = title2.size
    mw, mh = title.size
    y_below = t2h  # id-title sits directly below title_2

    base.paste(title, (0, y_below))          # left side: id-title only
    base.paste(title2, (bw - t2w, 0))        # right side: title_2 on top
    base.paste(title, (bw - mw, y_below))    # right side: id-title below

    # --- 3. Two vertical 1px black lines, 27px in from each edge ----------
    # draw = ImageDraw.Draw(base)
    # draw.line([(LINE_MARGIN, 0), (LINE_MARGIN, bh - 1)], fill=(4, 32, 48), width=1)
    # draw.line([(bw - 1 - LINE_MARGIN, 0), (bw - 1 - LINE_MARGIN, bh - 1)],
    #           fill=(4, 32, 48), width=1)

    base.save(output_path)
    return base


def build_fc(count, main_path=None, output_path=None, target_w=3312):
    """Tile P_main.png horizontally `count` times and save as FC.png.

    Preserves the 8-bit palette of the source image.

    Args:
        count: how many copies to place side by side (e.g. fabric width = 3).
        main_path: source image; defaults to images/P_main.png.
        output_path: output image; defaults to images/FC.png.
        target_w: chuan hoa chieu rong dau ra (px). width < target_w -> pad deu
            2 ben; width > target_w -> cat gon deu 2 ben. Mac dinh 3312.

    Returns:
        The output path (Path).
    """
    count = int(count)
    if count < 1:
        raise ValueError("count must be >= 1")

    target_w = int(target_w)
    if target_w < 1:
        raise ValueError("target_w must be >= 1")

    if main_path is None:
        main_path = PROJECT_ROOT / "images" / "P_main.png"
    if output_path is None:
        output_path = PROJECT_ROOT / "images" / "FC.png"

    img = Image.open(main_path)
    w, h = img.size

    canvas = Image.new(img.mode, (w * count, h))
    if img.mode == "P":
        canvas.putpalette(img.getpalette())  # keep the same 8-bit palette

    for i in range(count):
        canvas.paste(img, (i * w, 0))

    # --- Ve cac duong ke doc tai cac seam giua cac anh --------------------
    #   count = 1 -> khong ve
    #   count = 2 -> ve 1 line tai X = w        (vd: 1032)
    #   count = 3 -> ve 2 line tai X = w, 2w    (vd: 1032, 2064)
    #   tong quat: ve (count - 1) line tai X = i * w  voi i = 1..count-1
    if count > 1:
        LINE_RGB = (48, 48, 20)
        if canvas.mode == "P":
            palette = list(canvas.getpalette() or [])
            n = len(palette) // 3
            line_fill = None
            for j in range(n):
                if tuple(palette[j * 3:j * 3 + 3]) == LINE_RGB:
                    line_fill = j
                    break
            if line_fill is None and n < 256:
                palette += list(LINE_RGB)
                canvas.putpalette(palette)
                line_fill = n
            if line_fill is None:
                line_fill = 0
        else:
            line_fill = LINE_RGB

        draw = ImageDraw.Draw(canvas)
        for i in range(1, count):
            x = i * w - 1
            draw.line([(x, 0), (x, h - 1)], fill=line_fill, width=1)

    # --- Chuan hoa chieu rong ve dung TARGET_W -----------------------------
    #   width < TARGET_W : mo rong deu 2 ben (trai/phai) bang mau PAD_RGB
    #   width > TARGET_W : cat gon deu 2 ben ve TARGET_W
    TARGET_W = target_w
    PAD_RGB = (145, 210, 226)

    cur_w, cur_h = canvas.size
    print(f"[build_fc] tiled width = {cur_w}px (target = {TARGET_W}px)")

    if cur_w < TARGET_W:
        left = (TARGET_W - cur_w) // 2  # phan du le dồn sang phai
        if canvas.mode == "P":
            palette = list(canvas.getpalette() or [])
            n = len(palette) // 3
            fill_idx = None
            for i in range(n):
                if tuple(palette[i * 3:i * 3 + 3]) == PAD_RGB:
                    fill_idx = i
                    break
            if fill_idx is None and n < 256:
                palette += list(PAD_RGB)   # them mau moi vao palette
                fill_idx = n
            if fill_idx is None:
                fill_idx = 0               # het cho -> fallback
            padded = Image.new("P", (TARGET_W, cur_h), fill_idx)
            padded.putpalette(palette)
            padded.paste(canvas, (left, 0))
            canvas = padded
        else:
            rgb = canvas.convert("RGB") if canvas.mode != "RGB" else canvas
            padded = Image.new("RGB", (TARGET_W, cur_h), PAD_RGB)
            padded.paste(rgb, (left, 0))
            canvas = padded
    elif cur_w > TARGET_W:
        left = (cur_w - TARGET_W) // 2
        canvas = canvas.crop((left, 0, left + TARGET_W, cur_h))

    canvas.save(output_path)
    return output_path


if __name__ == "__main__":
    result = apply_titles(id="C559034D",
                          image_main_path="output_4/P.png",
                          output_path="output_4/P_main.png")
    build_fc(count=3,
             main_path="output_4/P_main.png",
             output_path="output_4/FC.png")