"""Convert an image to a 1-bit (black & white) image."""

from PIL import Image


def to_1bit(path, output_path, threshold=127):
    img = Image.open(path).convert("L")
    # Mirror vertically (flip top-bottom) first.
    img = img.transpose(Image.FLIP_TOP_BOTTOM)
    # Threshold to pure black/white, then store as a real 1-bit image (mode "1").
    bw = img.point(lambda p: 0 if p > threshold else 255).convert("1")
    bw.save(output_path)
    print(f"Saved 1-bit image: {output_path} ({bw.size[0]}x{bw.size[1]}, mode={bw.mode})")
    return bw