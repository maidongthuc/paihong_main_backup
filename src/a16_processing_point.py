import re
import xml.etree.ElementTree as ET

from src.a32_process_svg import _get_color

SVG_NS = "http://www.w3.org/2000/svg"
_NUM = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"


def path_bbox(d):
    """Tinh bbox (x0, y0, x1, y1) tu tat ca so trong thuoc tinh 'd' cua path."""
    nums = [float(n) for n in re.findall(_NUM, d)]
    xs = nums[0::2]
    ys = nums[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def paths_to_vlines(svg_in, svg_out, color=None):
    """Thay moi path bang 1 duong thang doc tai tam bbox, cao bang chieu cao bbox.

    `color`: None = xu ly tat ca path (ve lai mau den, dua ve cuoi root).
    Co mau (vd "#00ff00") = chi xu ly path co stroke mau do, thay tai cho
    (giu vi tri, mau stroke va stroke-width); cac path khac giu nguyen.
    """
    ET.register_namespace("", SVG_NS)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # Lay bbox cua tat ca path va nho parent de xoa
    parent_map = {c: p for p in root.iter() for c in p}
    paths = [el for el in root.iter()
             if el.tag.split("}")[-1] == "path" and el.get("d")]

    if color is not None:
        want = _norm_color(color)
        paths = [el for el in paths if _norm_color(_get_color(el, "stroke")) == want]
        for el in paths:
            x0, y0, x1, y1 = path_bbox(el.get("d"))
            cx = (x0 + x1) / 2
            p = ET.Element(f"{{{SVG_NS}}}path")
            p.set("d", f"M {cx:.3f} {y0:.3f} L {cx:.3f} {y1:.3f}")
            p.set("fill", "none")
            p.set("stroke", _get_color(el, "stroke"))
            p.set("stroke-width", el.get("stroke-width", "1"))
            parent = parent_map[el]
            idx = list(parent).index(el)
            parent.remove(el)
            parent.insert(idx, p)
        tree.write(svg_out, encoding="utf-8", xml_declaration=True)
        return svg_out

    boxes = [path_bbox(el.get("d")) for el in paths]

    # Xoa cac path cu
    for el in paths:
        parent_map[el].remove(el)

    # Ve duong thang doc tai tam moi bbox: PATH 2 DIEM (M ... L ...)
    for x0, y0, x1, y1 in boxes:
        cx = (x0 + x1) / 2
        p = ET.SubElement(root, f"{{{SVG_NS}}}path")
        p.set("d", f"M {cx:.3f} {y0:.3f} L {cx:.3f} {y1:.3f}")
        p.set("fill", "none")
        p.set("stroke", "black")
        p.set("stroke-width", "1")

    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    return svg_out


_NAMED = {"lime": "#00ff00", "blue": "#0000ff", "red": "#ff0000",
          "black": "#000000", "white": "#ffffff"}


def _norm_color(c):
    """Chuan hoa mau ve '#rrggbb' ('#0f0', 'lime', 'rgb(0,255,0)' -> '#00ff00')."""
    if not c:
        return None
    c = c.strip().lower().replace(" ", "")
    c = _NAMED.get(c, c)
    m = re.fullmatch(r"rgb\((\d+),(\d+),(\d+)\)", c)
    if m:
        return "#" + "".join(f"{int(v):02x}" for v in m.groups())
    if re.fullmatch(r"#[0-9a-f]{3}", c):
        return "#" + "".join(ch * 2 for ch in c[1:])
    return c
