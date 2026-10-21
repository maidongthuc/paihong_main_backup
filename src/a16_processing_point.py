import re
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
_NUM = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"


def path_bbox(d):
    """Tinh bbox (x0, y0, x1, y1) tu tat ca so trong thuoc tinh 'd' cua path."""
    nums = [float(n) for n in re.findall(_NUM, d)]
    xs = nums[0::2]
    ys = nums[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def paths_to_vlines(svg_in, svg_out):
    """Thay moi path bang 1 duong thang doc tai tam bbox, cao bang chieu cao bbox."""
    ET.register_namespace("", SVG_NS)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # Lay bbox cua tat ca path va nho parent de xoa
    parent_map = {c: p for p in root.iter() for c in p}
    paths = [el for el in root.iter()
             if el.tag.split("}")[-1] == "path" and el.get("d")]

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