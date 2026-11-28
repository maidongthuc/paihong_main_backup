import cairosvg
from pathlib import Path
from PIL import Image
import io
import glob
import os


def svg_to_png_with_size(svg_in, png_out, dpi=300):
    """Render SVG -> PNG at the given dpi (SVG units are points, 1/72 inch), save the file and print the size in mm."""
    scale = dpi / 72.0   # SVG user units are points (1/72 inch)

    png = cairosvg.svg2png(url=Path(svg_in).resolve().as_uri(),  # as_uri() escapes "#", "&", non-ASCII
                            background_color="white", scale=scale)

    with open(png_out, "wb") as f:
        f.write(png)

if __name__ == "__main__":
    folder = "svg_2_5"
    out_dir = "svg_3"
    os.makedirs(out_dir, exist_ok=True)
    for root, _, files in os.walk(folder):
        for name in files:
            if not name.lower().endswith(".svg"):
                continue
            base = os.path.splitext(name)[0]
            svg_to_png_with_size(os.path.join(root, name), f"{out_dir}/{base}.png", dpi=72)