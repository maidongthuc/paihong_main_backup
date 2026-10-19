import re
import xml.etree.ElementTree as ET
from pathlib import Path
import cairosvg

PT_TO_MM = 25.4 / 72   # 1 point = 1/72 inch = 0.352777... mm


def get_svg_size_mm(svg_path):
    """Physical size of the SVG (user unit = point, PDF system at 72 DPI)."""
    tree = ET.parse(svg_path)
    root = tree.getroot()

    # prefer viewBox (most reliable), fall back to width/height
    vb = root.get("viewBox")
    if vb:
        _, _, w, h = [float(x) for x in re.split(r"[,\s]+", vb.strip())]
    else:
        w = float(re.sub(r"[^\d.]", "", root.get("width")))
        h = float(re.sub(r"[^\d.]", "", root.get("height")))

    w_mm = w * PT_TO_MM
    h_mm = h * PT_TO_MM
    print(f"{w} x {h} pt  ->  {w_mm} mm x {h_mm} mm")
    return w_mm, h_mm

def calculate_pixel_value(svg_path, pixels_per_inch, courses_per_cm, courses_per_pixel):
    w_mm, h_mm = get_svg_size_mm(svg_path)

    w_pixels = w_mm / 25.4 * pixels_per_inch
    h_pixels = h_mm / 20 * courses_per_cm

    w_pixels = round(w_pixels)
    h_pixels = round(h_pixels)
    return w_pixels, h_pixels

def svg_to_image_wh(svg_in, png_out, width, height):
    """Render SVG -> PNG at exactly width x height (px), stretching to fill the frame, WITHOUT keeping aspect ratio."""
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # If there's no viewBox, create one from the original width/height so stretching works correctly
    if root.get("viewBox") is None:
        w = root.get("width", str(width)).replace("px", "").replace("pt", "")
        h = root.get("height", str(height)).replace("px", "").replace("pt", "")
        root.set("viewBox", f"0 0 {float(w)} {float(h)}")

    # Force stretch to fill the frame, don't preserve aspect ratio / shape
    root.set("preserveAspectRatio", "none")

    svg_bytes = ET.tostring(root)

    cairosvg.svg2png(
        bytestring=svg_bytes,
        write_to=png_out,
        output_width=width,
        output_height=height,
        background_color="white",
    )
    return png_out