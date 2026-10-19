import os
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"


# ============================================================
#  CONFIG — sửa trực tiếp ở đây
# ============================================================
# INPUT_SVG   = "export_1.svg"
# OUTPUT_SVG  = "export_1_colored.svg"          # None -> thêm hậu tố _colored
# INDICES     = [145, 22, 143]                  # list index path cần đổi màu
# RGB         = (255, 0, 0)                     # màu stroke (r, g, b)
STROKE_WIDTH = None                           # None = giữ nguyên; hoặc đặt số, vd 2


def register_source_namespaces(svg_in):
    """Giữ prefix namespace gốc; bỏ qua prefix 'ns<số>' mà ET cấm đăng ký."""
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


def rgb_to_hex(rgb):
    r, g, b = rgb
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def color_paths(svg_in, indices, rgb, svg_out=None, stroke_width=None):
    if svg_out is None:
        svg_out = svg_in.replace(".svg", "_colored.svg")

    color = rgb_to_hex(rgb)
    register_source_namespaces(svg_in)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # path trong <defs> la glyph chu -> KHONG dem, khong doi mau
    glyph_paths = set()
    for defs in root.iter("{%s}defs" % SVG_NS):
        for p in defs.iter("{%s}path" % SVG_NS):
            glyph_paths.add(id(p))

    want = set(indices)
    idx = 0
    hit = 0
    for el in root.iter("{%s}path" % SVG_NS):
        if not el.get("d"):
            continue
        if id(el) in glyph_paths:
            continue
        if idx in want:
            # neu co style inline co the de len stroke -> go bo cho chac
            if el.get("style") is not None:
                del el.attrib["style"]
            el.set("stroke", color)
            if stroke_width is not None:
                el.set("stroke-width", str(stroke_width))
            hit += 1
        idx += 1

    missing = sorted(want - set(range(idx)))
    if missing:
        print(f"[canh bao] index vuot so path ({idx}): {missing}")

    ET.register_namespace("", SVG_NS)
    os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"{svg_in} -> {svg_out}  (doi mau {hit}/{len(want)} path -> {color}, tong {idx} path)")
    return svg_out


