import math
from svgpathtools import svg2paths2, wsvg, Path
# from a21_predict import predict_and_process
# Dung sai khi GỘP các đoạn thẳng THẲNG HÀNG thành 1 path 2-điểm ảo:
ANGLE_TOL_DEG = 3.0   # chênh hướng tối đa (độ) để coi 2 đoạn là cùng phương.
DIST_TOL = 2.0        # khoảng cách vuông góc tối đa để coi là cùng đường thẳng.


def _angle_with_ox(path: Path) -> float:
    """
    Tính góc (độ) giữa 'hướng chính' của path và trục nằm ngang Ox.

    Hướng chính lấy theo vector nối điểm đầu -> điểm cuối của path.
    Trả về góc trong khoảng (-180, 180], theo hệ toạ độ SVG (y hướng xuống).
    """
    start = path.point(0.0)   # số phức: real = x, imag = y
    end = path.point(1.0)
    dx = end.real - start.real
    dy = end.imag - start.imag

    # Nếu đầu và cuối trùng nhau (path khép kín), dùng bounding box làm hướng
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        xmin, xmax, ymin, ymax = path.bbox()
        dx = xmax - xmin
        dy = ymax - ymin

    return math.degrees(math.atan2(dy, dx))


def _center(path: Path) -> complex:
    """Tâm bounding box của path (dùng làm tâm xoay)."""
    xmin, xmax, ymin, ymax = path.bbox()
    return complex((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)


def _anchor_points(path: Path) -> list:
    """Danh sách điểm neo (anchor) của path: điểm đầu + điểm cuối mỗi đoạn."""
    if len(path) == 0:
        return []
    pts = [path[0].start]
    for seg in path:
        pts.append(seg.end)
    return pts


def _endpoint_distance(path: Path) -> float:
    """Khoảng cách giữa 2 điểm của path 2-điểm (điểm đầu -> điểm cuối)."""
    pts = _anchor_points(path)
    if len(pts) < 2:
        return 0.0
    return abs(pts[-1] - pts[0])


def _seg_endpoints(path: Path):
    """Trả về (p0, p1) nếu path là ĐOẠN THẲNG 2 điểm; ngược lại None."""
    pts = _anchor_points(path)
    if len(pts) != 2:
        return None
    return pts[0], pts[1]


def _longest_edge(path: Path):
    """Trả về (p0, p1) là 2 đầu mút của CẠNH DÀI NHẤT của path đa giác.

    Dùng khi index chỉ tới 1 path NHIỀU ĐIỂM (vd hình chữ nhật 4 điểm):
    thay vì bỏ qua (vì không phải đoạn 2 điểm), ta lấy cạnh dài nhất làm
    đoạn thẳng chính để tính góc xoay.

    - Cạnh = cặp điểm neo LIÊN TIẾP.
    - Nếu path KHÉP KÍN (điểm cuối trùng điểm đầu, vd hcn) thì tính thêm
      cạnh nối điểm cuối -> điểm đầu.
    Trả None nếu không đủ điểm / mọi cạnh đều ~0.
    """
    pts = _anchor_points(path)
    if len(pts) < 2:
        return None
    closed = abs(pts[-1] - pts[0]) < 1e-9
    if closed:
        pts = pts[:-1]              # bỏ điểm cuối trùng điểm đầu
    n = len(pts)
    if n < 2:
        return None
    edges = n if closed else n - 1  # kín: có cạnh nối vòng; hở: không
    best = None
    for k in range(edges):
        a = pts[k]
        b = pts[(k + 1) % n]
        d = abs(b - a)
        if best is None or d > best[0]:
            best = (d, a, b)
    if best is None or best[0] < 1e-9:
        return None
    return best[1], best[2]


def _point_line_distance(p: complex, a: complex, b: complex) -> float:
    """Khoảng cách vuông góc từ điểm p tới đường thẳng qua a, b."""
    ab = b - a
    L = abs(ab)
    if L < 1e-9:
        return abs(p - a)
    # |cross(ab, p-a)| / |ab|
    return abs((ab.conjugate() * (p - a)).imag) / L


def _collinear(seg1, seg2, angle_tol_deg: float, dist_tol: float) -> bool:
    """True nếu 2 đoạn thẳng THẲNG HÀNG (cùng phương + cùng đường thẳng).

    - Cùng phương: góc giữa 2 vector hướng <= angle_tol_deg (hoặc ~180°).
    - Cùng đường: 2 đầu mút của seg2 cách đường thẳng của seg1 <= dist_tol.
      (khoảng hở giữa 2 đoạn không quan trọng, chỉ cần nằm trên cùng 1 line)
    """
    a0, a1 = seg1
    b0, b1 = seg2
    da = a1 - a0
    db = b1 - b0
    if abs(da) < 1e-9 or abs(db) < 1e-9:
        return False
    # góc giữa 2 hướng (0..90, coi cùng phương nếu gần 0 hoặc gần 180)
    cross = (da.conjugate() * db).imag
    dot = (da.conjugate() * db).real
    ang = math.degrees(math.atan2(abs(cross), abs(dot)))  # 0..90
    if ang > angle_tol_deg:
        return False
    # 2 đầu mút seg2 phải nằm trên đường thẳng của seg1
    return (_point_line_distance(b0, a0, a1) <= dist_tol and
            _point_line_distance(b1, a0, a1) <= dist_tol)


def _merge_collinear_segments(seg_items, angle_tol_deg: float, dist_tol: float):
    """Gộp các đoạn thẳng THẲNG HÀNG thành các path 2-điểm ảo.

    Args:
        seg_items: list (index, (p0, p1)) của các path 2-điểm.
    Returns:
        list dict: {"members": [idx...], "p0": complex, "p1": complex,
                    "distance": float} — mỗi cụm là 1 path 2-điểm ảo,
        p0/p1 là 2 đầu mút XA NHẤT của cụm sau khi gộp.
    """
    n = len(seg_items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    # nối 2 đoạn cùng cụm nếu thẳng hàng
    for i in range(n):
        for j in range(i + 1, n):
            if _collinear(seg_items[i][1], seg_items[j][1],
                          angle_tol_deg, dist_tol):
                union(i, j)

    groups = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(k)

    result = []
    for members in groups.values():
        # gom tất cả đầu mút của cụm, tìm cặp XA NHẤT làm 2 điểm ảo
        pts = []
        idxs = []
        for k in members:
            idx, (p0, p1) = seg_items[k]
            idxs.append(idx)
            pts.extend([p0, p1])
        best = (0.0, pts[0], pts[0])
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                dpair = abs(pts[a] - pts[b])
                if dpair > best[0]:
                    best = (dpair, pts[a], pts[b])
        result.append({
            "members": sorted(idxs),
            "p0": best[1],
            "p1": best[2],
            "distance": best[0],
        })
    return result


def rotate_longest_path_to_horizontal(svg_in: str,
                                      indices: list,
                                      svg_out: str = None) -> dict:
    """
    Args:
        svg_in:  đường dẫn file .svg đầu vào.
        indices: list các chỉ số path cần xét, ví dụ [0, 2, 5].
                 Chỉ xét các path CÓ ĐÚNG 2 ĐIỂM. Trước khi chọn, các đoạn
                 THẲNG HÀNG sẽ được GỘP thành path 2-điểm ảo; cụm có khoảng
                 cách 2 điểm LỚN NHẤT được chọn làm path chính.
        svg_out: đường dẫn file .svg đầu ra. Mặc định: thêm hậu tố "_rotated".

    Returns:
        dict thông tin: index path được chọn, độ dài, góc gốc so Ox,
        tâm xoay, góc đã xoay, và đường dẫn file đã lưu.
    """
    # 1) Đọc SVG: paths là list[Path], attributes là list[dict] (thuộc tính từng <path>)
    paths, attributes, svg_attr = svg2paths2(svg_in)

    if not paths:
        raise ValueError("File SVG không chứa <path> nào.")

    # Lọc index hợp lệ
    valid = [i for i in indices if 0 <= i < len(paths)]
    if not valid:
        raise ValueError(
            f"Không có index hợp lệ. File chỉ có {len(paths)} path (0..{len(paths)-1})."
        )

    # 2) Lấy đoạn thẳng đại diện cho mỗi index:
    #    - Path 2 điểm  -> chính đoạn đó.
    #    - Path nhiều điểm (vd hình chữ nhật) -> lấy CẠNH DÀI NHẤT.
    seg_items = []
    for i in valid:
        ep = _seg_endpoints(paths[i])
        if ep is None:
            ep = _longest_edge(paths[i])   # hcn/đa giác -> cạnh dài nhất
        if ep is not None:
            seg_items.append((i, ep))
    if not seg_items:
        raise ValueError(
            "Không lấy được đoạn thẳng nào từ các index đã cho để làm path chính."
        )

    # 2b) BƯỚC GỘP: nối các đoạn 2-điểm THẲNG HÀNG lại với nhau thành các
    #     path 2-điểm ẢO (dùng 2 đầu mút xa nhất của cụm). Nhờ vậy nhiều
    #     đoạn rời nhưng cùng nằm trên 1 đường thẳng được coi là 1 path dài.
    clusters = _merge_collinear_segments(
        seg_items, angle_tol_deg=ANGLE_TOL_DEG, dist_tol=DIST_TOL)

    # 3) Chọn cụm có KHOẢNG CÁCH 2 ĐIỂM LỚN NHẤT làm path chính.
    main = max(clusters, key=lambda c: c["distance"])
    p0, p1 = main["p0"], main["p1"]
    longest_idx = main["members"][0]        # index đại diện (đoạn đầu của cụm)

    # 4) Tính độ dốc so với Ox và tâm xoay TỪ 2 ĐIỂM ẢO của cụm.
    dx = p1.real - p0.real
    dy = p1.imag - p0.imag
    angle = math.degrees(math.atan2(dy, dx))          # góc so với Ox
    origin = complex((p0.real + p1.real) / 2.0,
                     (p0.imag + p1.imag) / 2.0)         # tâm = trung điểm cụm

    # Góc cần xoay để đưa path về nằm ngang: quay ngược lại 'angle'
    rot = -angle + 90

    # 4) Xoay TOÀN BỘ các path quanh cùng 1 tâm 'origin'
    #    -> giữ nguyên quan hệ tương đối giữa các path.
    rotated_paths = [p.rotated(rot, origin=origin) for p in paths]

    # 5) Tính lại 'd' cho mỗi path và xoá 'transform' cũ (nếu có),
    #    vì phép xoay đã được nung trực tiếp vào toạ độ (d).
    new_attributes = []
    for attr in attributes:
        a = dict(attr)
        a.pop("d", None)          # d sẽ được wsvg ghi lại từ hình học mới
        a.pop("transform", None)  # tránh xoay 2 lần
        new_attributes.append(a)

    # 6) Tính lại bounding box của TOÀN BỘ hình sau khi xoay
    #    -> cập nhật viewBox/width/height để ảnh không bị lệch/cắt.
    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    for p in rotated_paths:
        if len(p) == 0:
            continue
        x0, x1, y0, y1 = p.bbox()
        xmins.append(x0); xmaxs.append(x1)
        ymins.append(y0); ymaxs.append(y1)

    new_svg_attr = dict(svg_attr) if svg_attr else {}
    if xmins:
        pad = 1.0  # đệm nhỏ để nét vẽ không sát mép
        min_x = min(xmins) - pad
        min_y = min(ymins) - pad
        w = (max(xmaxs) - min(xmins)) + 2 * pad
        h = (max(ymaxs) - min(ymins)) + 2 * pad

        # viewBox mới bao trọn hình đã xoay
        new_svg_attr["viewBox"] = f"{min_x:.3f} {min_y:.3f} {w:.3f} {h:.3f}"
        # Đồng bộ width/height theo kích thước thực của hình
        new_svg_attr["width"] = f"{w:.3f}"
        new_svg_attr["height"] = f"{h:.3f}"

    # 7) Lưu lại
    if svg_out is None:
        svg_out = svg_in.rsplit(".", 1)[0] + "_rotated.svg"

    wsvg(rotated_paths,
         attributes=new_attributes,
         svg_attributes=new_svg_attr,
         filename=svg_out)

    return {
        "selected_index": longest_idx,
        "selected_members": main["members"],   # các path gộp lại thành cụm
        "endpoint_distance": main["distance"],  # khoảng cách 2 điểm ảo
        "angle_with_ox_deg": angle,
        "rotation_applied_deg": rot,
        "rotation_center": (origin.real, origin.imag),
        "output_file": svg_out,
    }
def rotate_svg_by_angle(svg_in: str,
                        angle: float,
                        svg_out: str = None,
                        origin: complex = None) -> dict:
    """
    Xoay TOÀN BỘ SVG một góc cho trước rồi lưu lại.
    Tính lại 'd' cho từng path và cập nhật viewBox/width/height
    để hình không bị lệch/cắt (giống rotate_longest_path_to_horizontal).
 
    Args:
        svg_in:  đường dẫn file .svg đầu vào.
        angle:   góc xoay (độ). Dương = theo chiều kim đồng hồ
                 trong hệ toạ độ SVG (trục y hướng xuống).
        svg_out: đường dẫn file .svg đầu ra. Mặc định thêm hậu tố "_rotated".
        origin:  tâm xoay (số phức x+yj). Mặc định = tâm bbox toàn hình.
 
    Returns:
        dict thông tin: góc đã xoay, tâm xoay, viewBox mới, file đã lưu.
    """
    # 1) Đọc SVG
    paths, attributes, svg_attr = svg2paths2(svg_in)
    if not paths:
        raise ValueError("File SVG không chứa <path> nào.")
 
    # 2) Xác định tâm xoay = tâm bounding box của toàn bộ hình (nếu chưa cho)
    if origin is None:
        xs0, xs1, ys0, ys1 = [], [], [], []
        for p in paths:
            if len(p) == 0:
                continue
            x0, x1, y0, y1 = p.bbox()
            xs0.append(x0); xs1.append(x1); ys0.append(y0); ys1.append(y1)
        if xs0:
            origin = complex((min(xs0) + max(xs1)) / 2.0,
                             (min(ys0) + max(ys1)) / 2.0)
        else:
            origin = complex(0, 0)
 
    # 3) Xoay tất cả path quanh cùng tâm -> giữ quan hệ tương đối
    rotated_paths = [p.rotated(angle, origin=origin) for p in paths]
 
    # 4) Xoá 'd' và 'transform' cũ (d sẽ ghi lại từ hình học mới)
    new_attributes = []
    for attr in attributes:
        a = dict(attr)
        a.pop("d", None)
        a.pop("transform", None)
        new_attributes.append(a)
 
    # 5) Tính lại bbox toàn hình sau xoay -> cập nhật viewBox/width/height
    xmins, xmaxs, ymins, ymaxs = [], [], [], []
    for p in rotated_paths:
        if len(p) == 0:
            continue
        x0, x1, y0, y1 = p.bbox()
        xmins.append(x0); xmaxs.append(x1)
        ymins.append(y0); ymaxs.append(y1)
 
    new_svg_attr = dict(svg_attr) if svg_attr else {}
    if xmins:
        pad = 1.0
        min_x = min(xmins) - pad
        min_y = min(ymins) - pad
        w = (max(xmaxs) - min(xmins)) + 2 * pad
        h = (max(ymaxs) - min(ymins)) + 2 * pad
        new_svg_attr["viewBox"] = f"{min_x:.3f} {min_y:.3f} {w:.3f} {h:.3f}"
        new_svg_attr["width"] = f"{w:.3f}"
        new_svg_attr["height"] = f"{h:.3f}"
 
    # 6) Lưu lại
    if svg_out is None:
        svg_out = svg_in.rsplit(".", 1)[0] + "_rotated.svg"
 
    wsvg(rotated_paths,
         attributes=new_attributes,
         svg_attributes=new_svg_attr,
         filename=svg_out)
 
    return {
        "rotation_applied_deg": angle,
        "rotation_center": (origin.real, origin.imag),
        "viewBox": new_svg_attr.get("viewBox"),
        "output_file": svg_out,
    }

# import os
# if __name__ == "__main__":
#     # Ví dụ dùng:
#     # info = rotate_longest_path_to_horizontal(
#     #     svg_in="svg_9/svg_1_region_1.svg",
#     #     indices=[4, 6, 8],
#     #     svg_out="output.svg",
#     # )

#     folder = "svg_9"
#     out_dir = "svg_10"
#     os.makedirs(out_dir, exist_ok=True)

#     for root, _, files in os.walk(folder):
#         print(f"Đang xử lý folder: {root} ...")
#         for i, name in enumerate(files):
#             in_path = os.path.join(root, name)
#             result = predict_and_process(
#                 path_svg=in_path,
#                 model_path="path_selector_dl_line_error_2_rotate.pt",
#                 threshold=0.9,
#             )
#             # Model co the KHONG chon path nao (prob deu < threshold) -> result rong.
#             # Trong truong hop do: bo qua (khong xoay) va copy nguyen ban sang out_dir.
#             if not result:
#                 print(f"  [bo qua] {name}: model khong chon path nao (result rong).")
#                 import shutil
#                 shutil.copy(in_path, os.path.join(out_dir, name))
#                 continue
#             try:
#                 rotate_longest_path_to_horizontal(in_path, result, os.path.join(out_dir, name))
#             except ValueError as e:
#                 print(f"  [bo qua] {name}: {e}")
#                 import shutil
#                 shutil.copy(in_path, os.path.join(out_dir, name))
