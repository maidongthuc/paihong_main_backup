import os
import sys
import xml.etree.ElementTree as ET

STROKE = "#000000"
STROKE_WIDTH = "1"
SVG_NS = "http://www.w3.org/2000/svg"


def register_source_namespaces(svg_in):
    """Keep the original namespace prefixes; skip prefixes like 'ns<number>' that ET forbids registering."""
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


def change_stroke(svg_in, svg_out,
                  stroke=STROKE, stroke_width=STROKE_WIDTH):
    register_source_namespaces(svg_in)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # Paths inside <defs> are letter glyphs (referenced by <use>),
    # not actual drawing elements -> skip them so text is not broken.
    glyph_paths = set()
    for defs in root.iter("{%s}defs" % SVG_NS):
        for p in defs.iter("{%s}path" % SVG_NS):
            glyph_paths.add(id(p))

    n = 0
    for el in root.iter():
        if el.tag.split("}")[-1] != "path":
            continue
        if not el.get("d"):
            continue
        if id(el) in glyph_paths:
            continue
        # remove inline style (it may override stroke/fill)
        if el.get("style") is not None:
            del el.attrib["style"]
        el.set("fill", "none")
        el.set("stroke", stroke)
        el.set("stroke-width", stroke_width)
        n += 1

    ET.register_namespace("", SVG_NS)
    os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"{svg_in} -> {svg_out}  ({n} paths changed stroke)")