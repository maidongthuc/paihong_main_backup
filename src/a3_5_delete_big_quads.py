import os
import xml.etree.ElementTree as ET
from svgelements import Path, Line, Close, Move

AREA_MAX = 100000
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


def polygon_points(d):
    """Return a list of points if the path contains only straight segments; otherwise None."""
    try:
        path = Path(d)
    except Exception:
        return None

    pts = []
    for seg in path:
        if isinstance(seg, Move):
            p = seg.end
            pts.append((p.x, p.y))
        elif isinstance(seg, (Line, Close)):
            p = seg.end
            pts.append((p.x, p.y))
        else:
            # circular arc / bezier present -> not a straight polygon
            return None
    return pts


def dedup_closed(pts, eps=1e-6):
    """Remove consecutive duplicate points and the final point equal to the first (due to L/Z repetition)."""
    def same(a, b):
        return abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps

    # remove consecutive duplicate points
    cleaned = []
    for p in pts:
        if not cleaned or not same(cleaned[-1], p):
            cleaned.append(p)

    # remove the final point if it matches the first point (M...L back to start + Z)
    while len(cleaned) >= 2 and same(cleaned[0], cleaned[-1]):
        cleaned.pop()

    return cleaned


def shoelace_area(pts):
    n = len(pts)
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def is_big_quad(d):
    pts = polygon_points(d)
    if pts is None:
        return False
    pts = dedup_closed(pts)
    if len(pts) != 4:
        return False
    return shoelace_area(pts) > AREA_MAX


def clean_svg(svg_in, svg_out):
    register_source_namespaces(svg_in)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # paths inside <defs> are glyphs -> ignore them
    glyph_paths = set()
    for defs in root.iter("{%s}defs" % SVG_NS):
        for p in defs.iter("{%s}path" % SVG_NS):
            glyph_paths.add(id(p))

    # child -> parent map so the element can be removed
    parent_of = {c: p for p in root.iter() for c in p}

    removed = 0
    for el in list(root.iter("{%s}path" % SVG_NS)):
        if id(el) in glyph_paths:
            continue
        d = el.get("d")
        if not d:
            continue
        if is_big_quad(d):
            parent = parent_of.get(el)
            if parent is not None:
                parent.remove(el)
                removed += 1

    ET.register_namespace("", SVG_NS)
    os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"{svg_in} -> {svg_out}  (removed {removed} large quadrilateral paths)")
