import os
import numpy as np
import xml.etree.ElementTree as ET
from PIL import Image
from scipy import ndimage
from svgelements import Path

SVG_NS = "http://www.w3.org/2000/svg"
MIN_AREA = 10000          # only consider regions whose area (in px) is greater than this threshold
THRESHOLD = 254           # binarize the label image to separate black regions
CONNECTIVITY = 2          # 8-neighbor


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


WHITE = (255, 255, 255)   # màu nền trong ảnh label svg_5

# --- Lọc path trước khi đưa vào file region (giảm dung lượng) ---
# Bỏ path NHỎ nằm trong CỤM DÀY (vd lưới lỗ đục / halftone hàng chục nghìn chấm),
# giữ path nhỏ đứng riêng lẻ (mũi tên, vạch đánh dấu...). Đơn vị: SVG user unit (pt).
SMALL_PATH_MAX_SIZE = 5.0     # path "nhỏ" khi cạnh lớn nhất của bbox < giá trị này
CLUSTER_RADIUS = 10.0         # bán kính tìm hàng xóm quanh tâm path nhỏ
CLUSTER_MIN_NEIGHBORS = 3     # >= bấy nhiêu path nhỏ khác trong bán kính -> coi là cụm dày, bỏ
DUP_DECIMALS = 1              # path trùng: bbox + d (làm tròn số) giống hệt nhau -> bỏ bản sau


def _dedupe_key(d, bb):
    """Khóa so sánh path trùng: bbox làm tròn + chuỗi d đã chuẩn hóa số."""
    import re
    norm = re.sub(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?",
                  lambda m: f"{float(m.group()):.{DUP_DECIMALS}f}", d)
    return (tuple(round(v, DUP_DECIMALS) for v in bb), " ".join(norm.split()))


def filter_paths(items):
    """items: list of (el, d, bbox) -> list giữ lại; bỏ path trùng và path nhỏ trong cụm dày.

    Returns (kept, n_duplicate, n_cluster).
    """
    from scipy.spatial import cKDTree

    # 1) path trùng lặp (cùng hình, cùng vị trí)
    seen, uniq = set(), []
    for it in items:
        key = _dedupe_key(it[1], it[2])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(it)
    n_dup = len(items) - len(uniq)

    # 2) path nhỏ nằm trong cụm dày
    small_idx = [i for i, (_, _, bb) in enumerate(uniq)
                 if max(bb[2] - bb[0], bb[3] - bb[1]) < SMALL_PATH_MAX_SIZE]
    drop = set()
    if len(small_idx) > CLUSTER_MIN_NEIGHBORS:
        centers = np.array([((uniq[i][2][0] + uniq[i][2][2]) / 2, (uniq[i][2][1] + uniq[i][2][3]) / 2)
                            for i in small_idx])
        tree = cKDTree(centers)
        counts = np.array([len(n) - 1 for n in tree.query_ball_point(centers, CLUSTER_RADIUS)])
        drop = {small_idx[k] for k in np.nonzero(counts >= CLUSTER_MIN_NEIGHBORS)[0]}
    kept = [it for i, it in enumerate(uniq) if i not in drop]
    return kept, n_dup, len(drop)


def build_labels(png_path):
    """Read the label image -> region labels by COLOR (each color = 1 region), plus area.

    a5 colors each region uniquely, with a white background. Here we use that color itself
    as the label (NO grayscale threshold, to avoid merging or mislabeling regions), background -> label 0.
    """
    rgb = np.asarray(Image.open(png_path).convert("RGB"))
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3)

    # encode each color as one integer, then factorize it into consecutive labels
    codes = (flat[:, 0].astype(np.int64) << 16) \
        | (flat[:, 1].astype(np.int64) << 8) \
        | flat[:, 2].astype(np.int64)
    uniq, inv = np.unique(codes, return_inverse=True)

    labels = inv.reshape(h, w).astype(np.int64)

    # move the white background label to 0
    white_code = (WHITE[0] << 16) | (WHITE[1] << 8) | WHITE[2]
    white_idx = np.searchsorted(uniq, white_code)
    if white_idx < len(uniq) and uniq[white_idx] == white_code:
        # swap labels: move white to 0, and move current 0 to white's position
        old0_mask = labels == 0
        labels[labels == white_idx] = -1
        labels[old0_mask] = white_idx
        labels[labels == -1] = 0

    n = len(uniq) - 1                       # minus background
    counts = np.bincount(labels.ravel(), minlength=len(uniq))
    areas = counts.astype(np.int64)         # areas[lbl], label 0 = background
    return labels, areas, n


def sample_points(d, k=7):
    """Representative points of the path: bbox center + several sample points along the path."""
    path = Path(d)
    pts = []
    bb = path.bbox()
    if bb:
        pts.append(((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0))
    try:
        length = path.length()
    except Exception:
        length = 0
    if length and length > 0:
        for i in range(k):
            t = (i + 0.5) / k
            p = path.point(t)
            pts.append((p.x, p.y))
    return pts


def label_at(labels, x, y, sx, sy):
    """Region label at SVG point (x, y); (sx, sy) = pixels per SVG unit."""
    h, w = labels.shape
    xi = int(round(x * sx))
    yi = int(round(y * sy))
    if 0 <= xi < w and 0 <= yi < h:
        return int(labels[yi, xi])
    return 0


def dominant_label(labels, areas, pts, sx, sy):
    """Choose the label that appears most often among the sample points (ignore background 0)."""
    votes = {}
    for x, y in pts:
        lbl = label_at(labels, x, y, sx, sy)
        if lbl == 0:
            continue
        votes[lbl] = votes.get(lbl, 0) + 1
    if not votes:
        return 0
    # prefer the label with more votes; ties break by choosing the larger-area label
    return max(votes, key=lambda l: (votes[l], areas[l]))


def viewbox_size(root):
    """Get (width, height) in user units (viewBox if present)."""
    vb = root.get("viewBox")
    if vb:
        parts = vb.replace(",", " ").split()
        if len(parts) == 4:
            return float(parts[2]), float(parts[3])
    # fallback: width/height bỏ đơn vị
    def num(s):
        if not s:
            return None
        return float("".join(c for c in s if (c.isdigit() or c in ".-")))
    return num(root.get("width")), num(root.get("height"))


def process(name, svg_dir, png_dir, out_root):
    base = os.path.splitext(name)[0]
    svg_in = os.path.join(svg_dir, name)
    png_in = os.path.join(png_dir, base + ".png")
    if not os.path.exists(png_in):
        print(f"[bỏ qua] không có ảnh label cho {name}")
        return

    labels, areas, n = build_labels(png_in)
    ph, pw = labels.shape          # (h, w) pixel

    register_source_namespaces(svg_in)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # pixels per SVG unit (cairosvg may scale pt -> px at 96/72)
    vw, vh = viewbox_size(root)
    sx = pw / vw if vw else 1.0
    sy = ph / vh if vh else 1.0

    # paths in <defs> are glyphs -> skip
    glyph = set()
    for defs in root.iter("{%s}defs" % SVG_NS):
        for p in defs.iter("{%s}path" % SVG_NS):
            glyph.add(id(p))

    # group paths by region label
    region_paths = {}     # label -> list of path elements (ET.Element)
    for el in root.iter("{%s}path" % SVG_NS):
        if id(el) in glyph:
            continue
        d = el.get("d")
        if not d:
            continue
        try:
            pts = sample_points(d)
        except Exception:
            continue
        lbl = dominant_label(labels, areas, pts, sx, sy)
        if lbl == 0:
            continue
        if areas[lbl] <= MIN_AREA:      # only large regions
            continue
        region_paths.setdefault(lbl, []).append(el)

    if not region_paths:
        print(f"{name}: no paths belong to regions larger than {MIN_AREA}")
        return

    out_dir = os.path.join(out_root, base)
    os.makedirs(out_dir, exist_ok=True)

    ET.register_namespace("", SVG_NS)
    width = root.get("width")
    height = root.get("height")
    viewbox = root.get("viewBox")

    saved = 0
    for lbl in sorted(region_paths, key=lambda l: -areas[l]):
        new_svg = ET.Element("{%s}svg" % SVG_NS)
        if width:   new_svg.set("width", width)
        if height:  new_svg.set("height", height)
        if viewbox: new_svg.set("viewBox", viewbox)
        for el in region_paths[lbl]:
            new_svg.append(el)      # copy reference (write out only, do not modify the original)
        ET.ElementTree(new_svg).write(
            os.path.join(out_dir, f"region_{lbl}.svg"),
            encoding="utf-8", xml_declaration=True,
        )
        saved += 1

    print(f"{name}: {saved} large regions, "
          f"{sum(len(v) for v in region_paths.values())} paths -> {out_dir}/")


def process_file(svg_path, png_path):
    """Nhóm path theo vùng cho 1 cặp (svg, png) truyền trực tiếp.

    Kết quả lưu CÙNG THƯ MỤC với file svg (KHÔNG tạo subfolder):
        <thu_muc_svg>/<ten_svg>_region_<id>.svg

    Args:
        svg_path: đường dẫn file SVG hình học.
        png_path: đường dẫn ảnh label (mỗi vùng 1 màu, nền trắng).

    Returns:
        list[str]: đường dẫn các file region đã lưu.
    """
    if not os.path.exists(svg_path):
        print(f"[skip] missing SVG file: {svg_path}")
        return []
    if not os.path.exists(png_path):
        print(f"[skip] missing label image: {png_path}")
        return []

    labels, areas, n = build_labels(png_path)
    ph, pw = labels.shape

    register_source_namespaces(svg_path)
    tree = ET.parse(svg_path)
    root = tree.getroot()

    vw, vh = viewbox_size(root)
    sx = pw / vw if vw else 1.0
    sy = ph / vh if vh else 1.0

    # paths in <defs> are glyphs -> skip
    glyph = set()
    for defs in root.iter("{%s}defs" % SVG_NS):
        for p in defs.iter("{%s}path" % SVG_NS):
            glyph.add(id(p))

    # collect paths + bbox, then drop duplicates / small paths in dense clusters
    items = []
    for el in root.iter("{%s}path" % SVG_NS):
        if id(el) in glyph:
            continue
        d = el.get("d")
        if not d:
            continue
        try:
            bb = Path(d).bbox()
        except Exception:
            continue
        if bb:
            items.append((el, d, bb))
    items, n_dup, n_cluster = filter_paths(items)
    if n_dup or n_cluster:
        print(f"{svg_path}: dropped {n_dup} duplicate paths, "
              f"{n_cluster} small paths in dense clusters (< {SMALL_PATH_MAX_SIZE} pt)")

    # group paths by region label
    region_paths = {}
    for el, d, _ in items:
        try:
            pts = sample_points(d)
        except Exception:
            continue
        lbl = dominant_label(labels, areas, pts, sx, sy)
        if lbl == 0:
            continue
        if areas[lbl] <= MIN_AREA:
            continue
        region_paths.setdefault(lbl, []).append(el)

    if not region_paths:
        print(f"{svg_path}: no paths belong to regions larger than {MIN_AREA}")
        return []

    # save in the same directory as the SVG, prefixed by the SVG filename
    out_dir = os.path.dirname(svg_path) or "."
    base = os.path.splitext(os.path.basename(svg_path))[0]

    ET.register_namespace("", SVG_NS)
    width = root.get("width")
    height = root.get("height")
    viewbox = root.get("viewBox")

    saved_files = []
    for lbl in sorted(region_paths, key=lambda l: -areas[l]):
        new_svg = ET.Element("{%s}svg" % SVG_NS)
        if width:   new_svg.set("width", width)
        if height:  new_svg.set("height", height)
        if viewbox: new_svg.set("viewBox", viewbox)
        for el in region_paths[lbl]:
            new_svg.append(el)
        out_path = os.path.join(out_dir, f"{base}_region_{lbl}.svg")
        ET.ElementTree(new_svg).write(
            out_path, encoding="utf-8", xml_declaration=True,
        )
        saved_files.append(out_path)

    print(f"{svg_path}: {len(saved_files)} large regions, "
          f"{sum(len(v) for v in region_paths.values())} paths -> same directory")
    return saved_files
