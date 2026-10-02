import os
import xml.etree.ElementTree as ET
from svgelements import Path, Matrix

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"


def register_source_namespaces(svg_in):
    known = {
        XLINK_NS: "xlink",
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


def get_href(el):
    """Get href or xlink:href."""
    return el.get("href") or el.get("{%s}href" % XLINK_NS)


def build_id_map(root):
    """Map id -> element for all elements that have an id."""
    return {el.get("id"): el for el in root.iter() if el.get("id")}


def use_matrix(el):
    """Transform matrix of <use>: translate(x,y) then apply transform."""
    M = Matrix()
    t = el.get("transform")
    if t:
        M = Matrix(t)
    x = float(el.get("x", 0) or 0)
    y = float(el.get("y", 0) or 0)
    if x or y:
        # x/y are applied before transform in the use coordinate system
        M = M * Matrix.translate(x, y)
    return M


def convert(svg_in, svg_out):
    register_source_namespaces(svg_in)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    id_map = build_id_map(root)
    parent_of = {c: p for p in root.iter() for c in p}

    n = 0
    for use in list(root.iter("{%s}use" % SVG_NS)):
        href = get_href(use)
        if not href or not href.startswith("#"):
            continue
        ref = id_map.get(href[1:])
        if ref is None:
            continue
        d = ref.get("d")
        if not d:
            # The referenced element is not a path with a 'd' attribute -> skip it
            continue

        # Bake the use transform into d
        M = use_matrix(use)
        try:
            baked = (Path(d) * M).d() if not M.is_identity() else Path(d).d()
        except Exception:
            continue

        # Create a new <path> while keeping the attributes of use except href/x/y/transform
        new_path = ET.Element("{%s}path" % SVG_NS)
        for k, v in use.attrib.items():
            key = k.split("}")[-1]
            if key in ("href", "x", "y", "transform"):
                continue
            new_path.set(k, v)
        new_path.set("d", baked)

        # Replace use with a path in the correct position
        parent = parent_of.get(use)
        if parent is None:
            continue
        idx = list(parent).index(use)
        parent.remove(use)
        parent.insert(idx, new_path)
        n += 1

    ET.register_namespace("", SVG_NS)
    os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"{svg_in} -> {svg_out}  (converted {n} <use> elements to <path>)")
