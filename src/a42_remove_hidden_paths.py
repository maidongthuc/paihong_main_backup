"""Loai bo cac path nam duoi (bi de trung) boi cac path ve sau.

Trong SVG, path xuat hien sau duoc ve len tren. Path i bi coi la "nam duoi"
neu gan nhu toan bo net cua no (>= `min_ratio`) nam cach cac path j > i
khong qua `tol` (don vi toa do SVG / viewBox).
"""

import xml.etree.ElementTree as ET

import numpy as np
import shapely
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

    # Tat ca diem mau (kem chi so path) va tat ca doan thang nho (kem chi so path)
    pts, pt_owner, segs, seg_owner = [], [], [], []
    for i, s in enumerate(subs):
        for p in s:
            a = np.asarray(p, dtype=float)
            pts.append(a)
            pt_owner.append(np.full(len(a), i))
            if len(a) >= 2:
                segs.append(np.stack([a[:-1], a[1:]], axis=1))   # (n-1, 2, 2)
                seg_owner.append(np.full(len(a) - 1, i))
    if not pts or not segs:
        tree.write(svg_out, encoding="utf-8", xml_declaration=True)
        return []
    pts, pt_owner = np.concatenate(pts), np.concatenate(pt_owner)
    segs, seg_owner = np.concatenate(segs), np.concatenate(seg_owner)

    # 1 chi muc khong gian cho moi doan + 1 truy van: diem nao nam cach doan nao <= tol
    index = shapely.STRtree(shapely.linestrings(segs))
    p_idx, s_idx = index.query(shapely.points(pts), predicate="dwithin", distance=tol)
    # chi tinh la "bi de" neu doan do thuoc path ve SAU (chi so lon hon)
    hit = seg_owner[s_idx] > pt_owner[p_idx]
    covered = np.zeros(len(pts), bool)
    covered[p_idx[hit]] = True

    n_pts = np.bincount(pt_owner, minlength=len(paths))
    n_cov = np.bincount(pt_owner[covered], minlength=len(paths))
    removed = []
    for i in range(len(paths)):
        if n_pts[i] == 0:
            continue
        ratio = n_cov[i] / n_pts[i]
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
