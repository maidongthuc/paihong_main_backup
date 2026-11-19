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


def join_near_paths(svg_in, svg_out, color=None, tol=1.0):
    """Noi cac path ho (dau/cuoi) gan nhau thanh 1 path.

    Hai path duoc noi khi diem dau hoac diem cuoi cua path nay cach diem dau hoac
    diem cuoi cua path kia <= `tol`. Path duoc dao chieu khi can, khe ho (neu co)
    duoc noi bang 1 doan thang. Noi lien tiep thanh chuoi (A-B-C-...).
    Path kin (Z hoac dau == cuoi) khong noi.

    `color`: None = xet tat ca path; co mau (vd "#00ff00") = chi xet path co stroke mau do.
    Path dau chuoi giu thuoc tinh (stroke, width, ...), cac path con lai bi xoa.
    Tra ve so lan noi.
    """
    from svgpathtools import Line, Path, parse_path

    ET.register_namespace("", SVG_NS)
    tree = ET.parse(svg_in)
    root = tree.getroot()
    parent_map = {c: p for p in root.iter() for c in p}

    want = _norm_color(color) if color is not None else None
    els, geoms = [], []
    for el in root.iter():
        if el.tag.split("}")[-1] != "path" or not el.get("d"):
            continue
        if want is not None and _norm_color(_get_color(el, "stroke")) != want:
            continue
        try:
            g = parse_path(el.get("d"))
        except Exception:
            continue
        if len(g) == 0 or g.isclosed() or abs(g.start - g.end) <= 1e-9 or "z" in el.get("d").lower():
            continue
        els.append(el)
        geoms.append(g)

    n = len(els)
    # endpoint k: path k // 2, k % 2 == 0 -> diem dau, 1 -> diem cuoi
    pts = [p for g in geoms for p in (g.start, g.end)]

    # Cac cap diem cuoi gan nhau, gan nhat truoc
    cand = []
    for i in range(2 * n):
        for j in range(i + 1, 2 * n):
            if i // 2 == j // 2:
                continue
            d = abs(pts[i] - pts[j])
            if d <= tol:
                cand.append((d, i, j))
    cand.sort()

    # Moi diem cuoi chi noi 1 lan, khong tao vong (union-find)
    uf = list(range(n))

    def find(a):
        while uf[a] != a:
            uf[a] = uf[uf[a]]
            a = uf[a]
        return a

    link = {}
    for _, i, j in cand:
        if i in link or j in link:
            continue
        a, b = find(i // 2), find(j // 2)
        if a == b:
            continue
        uf[a] = b
        link[i] = j
        link[j] = i

    # Ghep tung chuoi: bat dau tu path co 1 dau tu do
    used = [False] * n
    joins = 0
    for s in range(n):
        if used[s]:
            continue
        # tim dau chuoi: di nguoc theo link tu diem dau cua s
        start, end_k = s, 2 * s          # dang di ra tu diem dau cua s
        seen = {s}
        while end_k in link:
            nk = link[end_k]
            p = nk // 2
            if p in seen:
                break
            seen.add(p)
            start = p
            end_k = nk ^ 1               # dau con lai cua p
        # end_k la diem cuoi tu do cua path `start` -> chuoi bat dau tu do
        first_k = end_k
        chain = []                       # (path, dao chieu?)
        k = first_k
        while True:
            p = k // 2
            used[p] = True
            chain.append((p, k % 2 == 1))   # bat dau tu diem cuoi -> dao chieu
            out_k = k ^ 1
            if out_k not in link:
                break
            k = link[out_k]
        if len(chain) == 1:
            continue

        segs = []
        for p, rev in chain:
            g = geoms[p].reversed() if rev else geoms[p]
            if segs and abs(segs[-1].end - g.start) > 1e-9:
                segs.append(Line(segs[-1].end, g.start))
            segs.extend(g)
        head = els[chain[0][0]]
        head.set("d", Path(*segs).d())
        for p, _ in chain[1:]:
            parent_map[els[p]].remove(els[p])
        joins += len(chain) - 1

    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    return joins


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
