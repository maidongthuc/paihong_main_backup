"""
Quét 1 folder chứa file SVG -> tách anchor point từ mỗi <path> -> xuất dataset
thô dạng CSV. Mỗi DÒNG là 1 anchor point. Cột `label` để mặc định 0 cho BẠN
TỰ ĐIỀN sau (1 = gai nhọn, 0 = thường).

Cột CSV:
    file        tên file SVG
    path_index  path thứ mấy trong file (0,1,2,...)
    path_id     thuộc tính id của <path> (nếu có)
    closed      1 nếu path khép kín (lệnh Z), 0 nếu hở
    point_index thứ tự anchor trong path (0,1,2,...)
    x, y        tọa độ anchor
    label       <-- BẠN ĐIỀN: 1 = gai nhọn, 0 = thường

Thứ tự dòng giữ đúng thứ tự anchor trong path, nên nhóm theo
(file, path_index) rồi sắp theo point_index là dựng lại được path.

Đường nối giữa 2 anchor coi là đoạn thẳng. Với đoạn cong C/S/Q/T/A chỉ lấy
điểm cuối làm anchor (bỏ control point).

Cách dùng:
    python build_raw_dataset.py /duong/dan/folder_svg -o dataset_raw.csv
"""

import os
import re
import csv
import glob
import argparse
import xml.etree.ElementTree as ET


# ---------- parse chuỗi 'd' của path thành anchor point ----------

_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_PARAMS = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7, "Z": 0}


def _close(a, b, eps=1e-6):
    return abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps


def parse_path_anchors(d):
    """Trả về list subpath: [{"points": [(x,y),...], "closed": bool}, ...]."""
    tokens = _TOKEN_RE.findall(d)
    i = 0
    subpaths = []
    cur = None
    cx = cy = 0.0
    start = (0.0, 0.0)
    cmd = None

    def new_sub(x, y):
        nonlocal cur
        cur = {"points": [(x, y)], "closed": False}
        subpaths.append(cur)

    while i < len(tokens):
        t = tokens[i]
        if t in _PARAMS:
            cmd = t
            i += 1
            if cmd in ("Z", "z"):
                if cur is not None:
                    cur["closed"] = True
                cx, cy = start
                cmd = None
                continue
        if cmd is None:
            i += 1
            continue

        up = cmd.upper()
        rel = cmd.islower()
        n = _PARAMS[up]
        args = []
        for _ in range(n):
            if i >= len(tokens):
                break
            args.append(float(tokens[i]))
            i += 1
        if len(args) < n:
            break

        if up == "M":
            x, y = args
            if rel:
                x, y = cx + x, cy + y
            cx, cy = x, y
            start = (x, y)
            new_sub(x, y)
            cmd = "l" if rel else "L"
        elif up == "L":
            x, y = args
            if rel:
                x, y = cx + x, cy + y
            cx, cy = x, y
            if cur is None:
                new_sub(x, y)
            else:
                cur["points"].append((x, y))
        elif up == "H":
            x = args[0]
            x = cx + x if rel else x
            cx = x
            (new_sub(cx, cy) if cur is None else cur["points"].append((cx, cy)))
        elif up == "V":
            y = args[0]
            y = cy + y if rel else y
            cy = y
            (new_sub(cx, cy) if cur is None else cur["points"].append((cx, cy)))
        else:
            ex, ey = args[-2], args[-1]
            if rel:
                ex, ey = cx + ex, cy + ey
            cx, cy = ex, ey
            (new_sub(ex, ey) if cur is None else cur["points"].append((ex, ey)))

    for sp in subpaths:
        pts = sp["points"]
        if sp["closed"] and len(pts) > 1 and _close(pts[0], pts[-1]):
            pts.pop()
    return subpaths


def _localname(tag):
    return tag.split("}", 1)[-1] if "}" in tag else tag


CSV_HEADER = ["file", "path_index", "path_id", "closed",
              "point_index", "x", "y", "label"]


def svg_to_rows(svg_path):
    """Đọc 1 file SVG -> list dòng CSV (mỗi anchor point 1 dòng)."""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    fname = os.path.basename(svg_path)
    rows = []
    idx = 0
    for el in root.iter():
        if _localname(el.tag) != "path":
            continue
        d = el.get("d", "")
        if not d.strip():
            continue
        pid = el.get("id", "")
        for sp in parse_path_anchors(d):
            pts = sp["points"]
            if len(pts) == 0:
                continue
            closed = 1 if sp["closed"] else 0
            for pi, (x, y) in enumerate(pts):
                rows.append([fname, idx, pid, closed, pi,
                             round(x, 4), round(y, 4), 0])  # label = 0, điền sau
            idx += 1
    return rows


def build(folder, out):
    svgs = sorted(glob.glob(os.path.join(folder, "**", "*.svg"), recursive=True))
    if not svgs:
        raise SystemExit(f"Không tìm thấy file .svg nào trong: {folder}")

    all_rows = []
    path_keys = set()
    for svg in svgs:
        rows = svg_to_rows(svg)
        all_rows.extend(rows)
        for r in rows:
            path_keys.add((r[0], r[1]))

    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(all_rows)

    print(f"Đã xuất: {out}")
    print(f"  File SVG    : {len(svgs)}")
    print(f"  Tổng path   : {len(path_keys)}")
    print(f"  Tổng anchor : {len(all_rows)}  (mỗi anchor 1 dòng)")
    print("  Cột 'label' đang để 0 hết -> mở CSV và điền 1 cho các điểm gai nhọn.")


if __name__ == "__main__":
    # ap = argparse.ArgumentParser()
    # ap.add_argument("folder", help="thư mục chứa các file .svg")
    # ap.add_argument("-o", "--out", default="dataset_raw.csv",
    #                 help="file CSV ra")
    # args = ap.parse_args()
    build("svg_16", "dataset_13.csv")