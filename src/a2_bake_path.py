import sys
from lxml import etree
from svgelements import Path, Matrix

SVG_NS = "http://www.w3.org/2000/svg"


def accumulated_matrix(el):
    """Combine transforms from the root down to the element (parent applied first, child applied later)."""
    chain = []
    node = el
    while node is not None:
        t = node.get("transform")
        if t:
            chain.append(t)
        node = node.getparent()
    # chain is currently from child -> root; apply the root first by multiplying from the outside in
    M = Matrix()
    for t in reversed(chain):      # root -> child
        M = M * Matrix(t)
    return M


def bake_svg(in_path, out_path):
    # huge_tree: cho phep node text > 10MB (vd anh raster base64 nhung trong file .ai/.pdf)
    tree = etree.parse(in_path, etree.XMLParser(huge_tree=True))
    root = tree.getroot()

    count = 0
    # 1) Bake into the path
    for el in root.iter("{%s}path" % SVG_NS):
        d_attr = el.get("d")
        if not d_attr:
            continue
        M = accumulated_matrix(el)
        if M.is_identity():
            continue
        path = Path(d_attr) * M
        el.set("d", path.d())
        if el.get("transform"):
            del el.attrib["transform"]
        count += 1

    # 2) Remove all <image> elements entirely
    for img in list(root.iter("{%s}image" % SVG_NS)):
        img.getparent().remove(img)

    # 3) Only now is it safe to remove transforms on <g>
    for g in root.iter("{%s}g" % SVG_NS):
        if g.get("transform"):
            del g.attrib["transform"]

    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return count