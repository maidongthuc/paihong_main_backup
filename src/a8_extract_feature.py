"""
Trích xuất feature từ mỗi <path> trong file SVG -> CSV để train LightGBM.

Cài đặt:
    pip install svgpathtools numpy pandas --break-system-packages

Đầu vào : thư mục chứa các file .svg
Đầu ra  : paths.csv (mỗi hàng = 1 path, kèm đầy đủ feature)
"""

import os
import glob
import numpy as np
import pandas as pd
from svgpathtools import svg2paths, Path


# =====================================================================
# NHÓM 1 — HÌNH HỌC CƠ BẢN (bản thân path nói gì về chính nó)
# =====================================================================
def basic_geometry(path: Path):
    xmin, xmax, ymin, ymax = path.bbox()
    w = xmax - xmin
    h = ymax - ymin

    start = path.start          # điểm bắt đầu (số phức: real=x, imag=y)
    end = path.end              # điểm kết thúc
    length = path.length()      # chu vi / độ dài đường
    try:
        area = abs(path.area())  # diện tích (chỉ có nghĩa nếu path kín)
    except Exception:
        area = 0.0

    try:
        is_closed = int(path.iscontinuous() and path.isclosed())
    except Exception:
        is_closed = 0
    num_segments = len(path)     # số đoạn (line/curve) tạo nên path

    # ---- ĐẾM SỐ ĐIỂM (number of points) ----
    # num_nodes  = số điểm neo (anchor): điểm nối giữa các đoạn
    # num_points = tổng số điểm gồm cả control point của đường cong Bézier
    from svgpathtools import Line, QuadraticBezier, CubicBezier, Arc
    num_points = 0
    num_curves = 0     # số đoạn cong
    num_lines = 0      # số đoạn thẳng
    for seg in path:
        if isinstance(seg, Line):
            num_points += 2            # start, end
            num_lines += 1
        elif isinstance(seg, QuadraticBezier):
            num_points += 3            # start, control, end
            num_curves += 1
        elif isinstance(seg, CubicBezier):
            num_points += 4            # start, control1, control2, end
            num_curves += 1
        elif isinstance(seg, Arc):
            num_points += 2            # start, end (cung tròn)
            num_curves += 1
        else:
            num_points += 2
    # num_nodes: mỗi segment thêm 1 điểm neo, +1 cho điểm đầu (nếu hở)
    num_nodes = num_segments + (0 if is_closed else 1)
    curve_ratio = num_curves / num_segments if num_segments else 0

    return {
        # bounding box
        "bbox_x": xmin, "bbox_y": ymin,
        "bbox_w": w, "bbox_h": h,
        "bbox_area": w * h,
        "aspect_ratio": w / h if h else 0,          # tỉ lệ ngang/dọc
        # start / end
        "start_x": start.real, "start_y": start.imag,
        "end_x": end.real, "end_y": end.imag,
        # kích thước
        "length": length,
        "area": area,
        "num_segments": num_segments,
        "num_points": num_points,      # tổng số điểm (gồm control point)
        "num_nodes": num_nodes,        # số điểm neo (anchor)
        "num_curves": num_curves,      # số đoạn cong
        "num_lines": num_lines,        # số đoạn thẳng
        "curve_ratio": curve_ratio,    # tỉ lệ đoạn cong / tổng đoạn
        "is_closed": is_closed,
    }


# =====================================================================
# NHÓM 2 — FEATURE HÌNH DẠNG (mô tả "trông như thế nào")
# =====================================================================
def shape_features(f: dict):
    length, area = f["length"], f["area"]
    bbox_area = f["bbox_area"] if f["bbox_area"] else 1e-9

    return {
        # độ đặc: diện tích path / diện tích bbox -> gần 1 = hình đầy (vuông/tròn),
        # gần 0 = mảnh/rỗng (đường, chữ)
        "fill_ratio": area / bbox_area,
        # độ gọn (compactness): hình tròn = cao, hình răng cưa/dài = thấp
        "compactness": (4 * np.pi * area) / (length ** 2) if length else 0,
        # length trên mỗi đơn vị chu vi bbox -> path càng "xoắn" càng cao
        "length_per_perimeter": length / (2 * (f["bbox_w"] + f["bbox_h"]) + 1e-9),
        # khoảng cách start->end; ~0 nghĩa là gần khép kín
        "start_end_dist": np.hypot(f["end_x"] - f["start_x"],
                                   f["end_y"] - f["start_y"]),
    }


# =====================================================================
# NHÓM 3 — VỊ TRÍ (tương đối trong toàn ảnh, chuẩn hoá 0..1)
# =====================================================================
def position_features(f: dict, canvas):
    cx = f["bbox_x"] + f["bbox_w"] / 2      # tâm path
    cy = f["bbox_y"] + f["bbox_h"] / 2
    W = canvas["w"] if canvas["w"] else 1e-9
    H = canvas["h"] if canvas["h"] else 1e-9

    # tâm ảnh
    img_cx = canvas["x"] + W / 2
    img_cy = canvas["y"] + H / 2

    return {
        "center_x_norm": (cx - canvas["x"]) / W,   # 0=trái, 1=phải
        "center_y_norm": (cy - canvas["y"]) / H,   # 0=trên, 1=dưới
        # khoảng cách tới tâm ảnh (chuẩn hoá) -> path ở giữa hay ngoài rìa
        "dist_to_center": np.hypot((cx - img_cx) / W, (cy - img_cy) / H),
    }


# =====================================================================
# NHÓM 4 — QUAN HỆ VỚI CÁC PATH KHÁC (ngữ cảnh trong cùng SVG)
# =====================================================================
def relational_features(all_feats: list[dict]):
    """Tính feature so sánh mỗi path với các path còn lại trong CÙNG svg."""
    areas = np.array([x["area"] for x in all_feats]) + 1e-9
    lengths = np.array([x["length"] for x in all_feats]) + 1e-9
    n = len(all_feats)

    # tâm các path để tính lồng nhau / khoảng cách
    centers = np.array([[x["bbox_x"] + x["bbox_w"] / 2,
                         x["bbox_y"] + x["bbox_h"] / 2] for x in all_feats])

    for i, f in enumerate(all_feats):
        # xếp hạng theo diện tích/độ dài trong nhóm (0=nhỏ nhất, 1=lớn nhất)
        f["area_rank"] = (areas < areas[i]).sum() / max(n - 1, 1)
        f["length_rank"] = (lengths < lengths[i]).sum() / max(n - 1, 1)
        # tỉ lệ diện tích so với path lớn nhất trong SVG
        f["area_ratio_to_max"] = areas[i] / areas.max()
        # tổng số path trong SVG (path đứng 1 mình khác path trong đám đông)
        f["num_paths_in_svg"] = n

        # đếm số path mà bbox của nó CHỨA path i (path i bị lồng bên trong)
        contained_in = 0
        for j, g in enumerate(all_feats):
            if i == j:
                continue
            if (g["bbox_x"] <= f["bbox_x"] and g["bbox_y"] <= f["bbox_y"] and
                g["bbox_x"] + g["bbox_w"] >= f["bbox_x"] + f["bbox_w"] and
                g["bbox_y"] + g["bbox_h"] >= f["bbox_y"] + f["bbox_h"]):
                contained_in += 1
        f["num_containers"] = contained_in

        # khoảng cách tới path gần nhất (path cô lập vs sát nhau)
        d = np.hypot(centers[:, 0] - centers[i, 0],
                     centers[:, 1] - centers[i, 1])
        d[i] = np.inf
        f["nearest_neighbor_dist"] = float(d.min()) if n > 1 else 0.0

    return all_feats


# =====================================================================
# XỬ LÝ 1 FILE SVG
# =====================================================================
# kích thước chuẩn: mọi SVG được scale sao cho cạnh dài nhất = giá trị này.
# -> feature tuyệt đối (length, area, bbox_w...) trở nên SO SÁNH ĐƯỢC giữa các SVG
#    (không còn phụ thuộc viewBox to/nhỏ). Model tổng quát tốt hơn sang SVG mới.
NORM_SIZE = 1000.0


def normalize_paths(paths):
    """CHUẨN HOÁ HÌNH HỌC trước khi trích feature:
      1. dời canvas về gốc (0,0),
      2. scale ĐỀU (cùng hệ số x & y -> KHÔNG méo hình) sao cho cạnh lớn nhất
         của canvas = NORM_SIZE.
    Trả về (paths_đã_chuẩn_hoá, canvas_mới). Path rỗng giữ nguyên vị trí (index
    không đổi -> path_id vẫn khớp nhãn)."""
    xs, ys, xe, ye = [], [], [], []
    for p in paths:
        if len(p) == 0:
            continue
        a, b, c, d = p.bbox()
        xs.append(a); xe.append(b); ys.append(c); ye.append(d)
    if not xs:
        return paths, None

    x0, y0 = min(xs), min(ys)
    w = max(xe) - x0
    h = max(ye) - y0
    scale = NORM_SIZE / max(w, h, 1e-9)     # 1 hệ số duy nhất -> giữ tỉ lệ

    norm = []
    for p in paths:
        if len(p) == 0:
            norm.append(p)                  # giữ path rỗng để index không lệch
            continue
        # dời gốc về (0,0) rồi scale đều
        norm.append(p.translated(complex(-x0, -y0)).scaled(scale))

    canvas = {"x": 0.0, "y": 0.0, "w": w * scale, "h": h * scale}
    return norm, canvas


def process_svg(svg_file: str):
    paths, attrs = svg2paths(svg_file)
    svg_id = os.path.splitext(os.path.basename(svg_file))[0]

    # chuẩn hoá hình học TRƯỚC khi trích feature (dời gốc + scale đều)
    paths, canvas = normalize_paths(paths)
    if canvas is None:
        return []

    feats = []
    for idx, p in enumerate(paths):
        if len(p) == 0:
            continue
        f = {"svg_id": svg_id, "path_id": f"{svg_id}_p{idx}"}
        g = basic_geometry(p)
        f.update(g)
        f.update(shape_features(g))
        f.update(position_features(g, canvas))
        feats.append(f)

    feats = relational_features(feats)  # cần cả nhóm mới tính được
    return feats


# =====================================================================
# CHẠY TRÊN CẢ THƯ MỤC
# =====================================================================
def main(svg_dir="svg_17", out_csv="dataset_16.csv"):
    rows = []
    for svg_file in glob.glob(os.path.join(svg_dir, "*.svg")):
        print(f"Đang trích xuất feature từ {svg_file} ...")
        rows.extend(process_svg(svg_file))

    df = pd.DataFrame(rows)
    # THÊM CỘT label THỦ CÔNG (1 = path đúng cần chọn, 0 = còn lại).
    # Ở đây tạm để 0; bạn tự đánh dấu path đúng cho mỗi svg_id.
    if "label" not in df.columns:
        df["label"] = 0

    df.to_csv(out_csv, index=False)
    print(f"Đã ghi {len(df)} path -> {out_csv}")
    print("Các cột feature:")
    print([c for c in df.columns if c not in ("svg_id", "path_id", "label")])


if __name__ == "__main__":
    main()