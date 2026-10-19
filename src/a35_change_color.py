from PIL import Image


def _hex_to_rgb(color):
    """'#ff0000' -> (255, 0, 0). Also accepts an (r, g, b) tuple."""
    if isinstance(color, (tuple, list)):
        return tuple(int(v) for v in color[:3])
    c = color.lstrip("#")
    if len(c) == 3:  # short form #f00
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def change_color(image_path, color, output_path=None, white_threshold=255):
    """Change every non-white pixel of an image to `color` (white stays white).

    Args:
        image_path (str): path to the input image.
        color (str | tuple): target color, e.g. "#ff0000" or (255, 0, 0).
        output_path (str): where to save. Defaults to overwriting the input.
        white_threshold (int): a pixel is treated as white (and left alone)
            only if all of R, G, B are >= this value. 255 = pure white only.

    Returns:
        str: the saved image path.
    """
    if output_path is None:
        output_path = image_path

    r, g, b = _hex_to_rgb(color)

    img = Image.open(image_path).convert("RGBA")
    px = img.load()
    w, h = img.size

    for y in range(h):
        for x in range(w):
            cr, cg, cb, ca = px[x, y]
            if ca == 0:
                continue  # skip fully transparent pixels
            # white pixel -> leave as is; everything else -> target color
            is_white = cr >= white_threshold and cg >= white_threshold and cb >= white_threshold
            if not is_white:
                px[x, y] = (r, g, b, ca)

    img.save(output_path)
    return output_path


if __name__ == "__main__":
    out = change_color("input.png", "#ff0000")
    print("Saved:", out)
