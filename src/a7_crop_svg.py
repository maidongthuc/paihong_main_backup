import os
import xml.etree.ElementTree as ET
from svgelements import Path, Matrix

SVG_NS = "http://www.w3.org/2000/svg"


def register_source_namespaces(svg_in):
    known = {
        "http://www.w3.org/1999/xlink": "xlink",
        "http://www.inkscape.org/namespaces/inkscape": "inkscape",
    }
    for _, (prefix, uri) in ET.iterparse(svg_in, events=["start-ns"]):
        if prefix.startswith("ns") and prefix[2:].isdigit():
            if uri in known:
                ET.register_namespace(known[uri], uri)
            continue
        try:
            ET.register_namespace(prefix, uri)
        except ValueError:
            pass


def content_bbox(paths):
    """Combined bbox of all paths: (xmin, ymin, xmax, ymax) or None."""
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    found = False
    for d in paths:
        try:
            bb = Path(d).bbox()
        except Exception:
            bb = None
        if not bb:
            continue
        x0, y0, x1, y1 = bb
        xmin = min(xmin, x0); ymin = min(ymin, y0)
        xmax = max(xmax, x1); ymax = max(ymax, y1)
        found = True
    if not found:
        return None
    return xmin, ymin, xmax, ymax


def crop_svg(svg_in, svg_out, pad=0.0):
    register_source_namespaces(svg_in)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    path_els = [el for el in root.iter("{%s}path" % SVG_NS) if el.get("d")]
    ds = [el.get("d") for el in path_els]

    bb = content_bbox(ds)
    if bb is None:
        print(f"[skip] {svg_in}: no paths to crop")
        return

    xmin, ymin, xmax, ymax = bb
    xmin -= pad; ymin -= pad; xmax += pad; ymax += pad
    width = max(xmax - xmin, 1e-9)
    height = max(ymax - ymin, 1e-9)

    # translate d to the new origin: subtract (xmin, ymin)
    shift = Matrix.translate(-xmin, -ymin)
    for el in path_els:
        try:
            el.set("d", (Path(el.get("d")) * shift).d())
        except Exception:
            pass

    # set dimensions according to the crop area
    root.set("width", f"{width:.6f}")
    root.set("height", f"{height:.6f}")
    root.set("viewBox", f"0 0 {width:.6f} {height:.6f}")

    ET.register_namespace("", SVG_NS)
    os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"{svg_in} -> {svg_out}  (crop {width:.1f}x{height:.1f}, {len(path_els)} paths)")
