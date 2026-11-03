"""Loai bo cac path nam duoi (bi de trung) boi cac path ve sau.

Trong SVG, path xuat hien sau duoc ve len tren. Path i bi coi la "nam duoi"
neu gan nhu toan bo net cua no (>= `min_ratio`) nam cach cac path j > i
khong qua `tol` (don vi toa do SVG / viewBox).
"""

import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import unary_union
from svgpathtools import parse_path

SVG_NS = "http://www.w3.org/2000/svg"


def _subpaths(d, step=0.5):
    """Tach path thanh cac doan lien (subpath), moi doan la list diem."""
    out = []
    for sub in parse_path(d).continuous_subpaths():
        pts = []
        for seg in sub:
            n = max(2, int(np.ceil(seg.length() / step)) + 1)
            pts += [(p.real, p.imag) for p in (seg.point(t) for t in np.linspace(0, 1, n))]
        out.append(pts)
    return out


def remove_hidden_paths(svg_in, svg_out, tol=1.0, min_ratio=0.95, step=0.5):
    """Xoa cac path bi path ve sau de trung len.

    Args:
        svg_in (str): file SVG vao.
        svg_out (str): file SVG ra.
        tol (float): khoang cach toi da (don vi SVG) de coi 1 diem la bi de.
        min_ratio (float): ti le diem bi de toi thieu de xoa path (0..1).
        step (float): khoang cach lay mau diem doc path.

    Returns:
        list[int]: chi so (theo thu tu trong file) cac path da xoa.
    """
    ET.register_namespace("", SVG_NS)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    parent_map = {c: p for p in root.iter() for c in p}
    paths = [el for el in root.iter()
             if el.tag.split("}")[-1] == "path" and el.get("d")]
    subs = [_subpaths(el.get("d"), step) for el in paths]

    removed = []
    for i, el in enumerate(paths):
        above = [LineString(p) for s in subs[i + 1:] for p in s if len(p) >= 2]
        if not above:
            continue
        cover = unary_union(above).buffer(tol)
        pts = np.array([p for s in subs[i] for p in s])
        if not len(pts):
            continue
        ratio = shapely.intersects_xy(cover, pts[:, 0], pts[:, 1]).mean()
        if ratio >= min_ratio:
            removed.append(i)
            print(f"path {i}: {ratio:.0%} covered -> removed")

    for i in removed:
        parent_map[paths[i]].remove(paths[i])

    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"Removed {len(removed)}/{len(paths)} hidden path(s) -> {svg_out}")
    return removed


if __name__ == "__main__":
    remove_hidden_paths("test/9h53.svg", "test/9h53_clean.svg")
