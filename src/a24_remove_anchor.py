"""
a24_remove_anchor.py — Xoá các anchor được model chọn khỏi path, rồi NỐI 2 điểm
hai bên lại với nhau bằng ĐƯỜNG THẲNG.

Ý tưởng:
  - Dùng a23_predict_anchor.predict_anchor() để lấy danh sách anchor cần xoá
    (mỗi anchor: path_index, point_index, x, y, prob).
  - Với mỗi path, parse 'd' thành chuỗi anchor GIỮ NGUYÊN lệnh vẽ tới từng anchor
    (L/C/Q/A...), rồi bỏ các anchor được chọn.
  - Rebuild 'd':
      * Nếu 2 anchor còn lại LIỀN NHAU trong path gốc -> giữ NGUYÊN lệnh gốc
        (không phá đường cong ở chỗ không đụng tới).
      * Nếu giữa chúng có anchor bị xoá -> NỐI bằng đường thẳng "L" (đúng yêu cầu
        "nối 2 điểm 2 bên lại với nhau").
  - point_index khớp cách đánh số của a23 (parse_path_anchors), path_index không đổi.

Cách dùng:
    python a24_remove_anchor.py                       # dùng TARGET bên dưới
    python a24_remove_anchor.py input.svg
    python a24_remove_anchor.py input.svg 0.9 out.svg
"""

import os
import re
import sys
import xml.etree.ElementTree as ET

# from a23_predict_anchor import predict_anchor

SVG_NS = "http://www.w3.org/2000/svg"

_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_PARAMS = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7, "Z": 0}


def _localname(tag):
    return tag.split("}", 1)[-1] if "}" in tag else tag


# ============================================================
#  parse 'd' -> subpaths, GIỮ lệnh vẽ tới từng anchor
#  (khớp anchor-numbering của a23; thêm thông tin 'incoming' để rebuild)
# ============================================================
def parse_path_segments(d):
    """Trả về list subpath, mỗi cái:
        {points: [(x,y)...], incoming: [None, cmd1, ...], closed: bool}
    incoming[k] = lệnh (dict) vẽ points[k] từ points[k-1]; incoming[0]=None.
    cmd dict: {"type": 'L'|'C'|'Q'|'A', "args": [...absolute...]}.
    H/V và M-ngầm được chuẩn hoá thành 'L'. C/Q/A giữ đủ control point (absolute).
    """
    tokens = _TOKEN_RE.findall(d)
    i = 0
    subpaths = []
    cur = None
    cx = cy = 0.0
    start = (0.0, 0.0)
    cmd = None

    def new_sub(x, y):
        nonlocal cur
        cur = {"points": [(x, y)], "incoming": [None], "closed": False}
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
                cur["incoming"].append({"type": "L", "args": [x, y]})
        elif up == "H":
            x = args[0]
            x = cx + x if rel else x
            cx = x
            if cur is None:
                new_sub(cx, cy)
            else:
                cur["points"].append((cx, cy))
                cur["incoming"].append({"type": "L", "args": [cx, cy]})
        elif up == "V":
            y = args[0]
            y = cy + y if rel else y
            cy = y
            if cur is None:
                new_sub(cx, cy)
            else:
                cur["points"].append((cx, cy))
                cur["incoming"].append({"type": "L", "args": [cx, cy]})
        elif up in ("C", "Q"):
            # chuyển toàn bộ control + endpoint sang absolute
            vals = args[:]
            if rel:
                for j in range(0, len(vals), 2):
                    vals[j] += cx
                    vals[j + 1] += cy
            ex, ey = vals[-2], vals[-1]
            cx, cy = ex, ey
            if cur is None:
                new_sub(ex, ey)
            else:
                cur["points"].append((ex, ey))
                cur["incoming"].append({"type": up, "args": vals})
        elif up in ("S", "T"):
            # smooth curve: phản chiếu control point của lệnh trước -> đổi sang
            # C / Q tuyệt đối để rebuild giữ nguyên hình cong.
            vals = args[:]
            if rel:
                for j in range(0, len(vals), 2):
                    vals[j] += cx
                    vals[j + 1] += cy
            prev = cur["incoming"][-1] if cur is not None and cur["incoming"] else None
            want = "C" if up == "S" else "Q"
            if prev is not None and prev["type"] == want:
                pcx, pcy = prev["args"][-4], prev["args"][-3]
                r1 = (2 * cx - pcx, 2 * cy - pcy)
            else:
                r1 = (cx, cy)
            full = [r1[0], r1[1]] + vals
            ex, ey = full[-2], full[-1]
            cx, cy = ex, ey
            if cur is None:
                new_sub(ex, ey)
            else:
                cur["points"].append((ex, ey))
                cur["incoming"].append({"type": want, "args": full})
        elif up == "A":
            rx, ry, rot, large, sweep, ex, ey = args
            if rel:
                ex, ey = cx + ex, cy + ey
            cx, cy = ex, ey
            if cur is None:
                new_sub(ex, ey)
            else:
                cur["points"].append((ex, ey))
                cur["incoming"].append(
                    {"type": "A", "args": [rx, ry, rot, large, sweep, ex, ey]})

    # closed + điểm đầu/cuối trùng -> bỏ điểm cuối (khớp a23).
    # Lệnh vẽ tới điểm cuối (thường là đường cong khép kín) được lưu vào
    # "close_cmd" để rebuild không biến đoạn khép thành đường thẳng.
    for sp in subpaths:
        pts = sp["points"]
        sp["close_cmd"] = None
        if sp["closed"] and len(pts) > 1 and \
           abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
            pts.pop()
            sp["close_cmd"] = sp["incoming"].pop()
    return subpaths


def _fmt(v):
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _emit(cmd, ex, ey):
    """Chuỗi lệnh SVG (absolute) cho 1 anchor. ex,ey = toạ độ anchor đích."""
    t = cmd["type"]
    a = cmd["args"]
    if t == "L":
        return f"L {_fmt(ex)} {_fmt(ey)}"
    if t == "Q":
        return f"Q {_fmt(a[0])} {_fmt(a[1])} {_fmt(a[2])} {_fmt(a[3])}"
    if t == "C":
        return (f"C {_fmt(a[0])} {_fmt(a[1])} {_fmt(a[2])} {_fmt(a[3])} "
                f"{_fmt(a[4])} {_fmt(a[5])}")
    if t == "A":
        return (f"A {_fmt(a[0])} {_fmt(a[1])} {_fmt(a[2])} "
                f"{int(a[3])} {int(a[4])} {_fmt(a[5])} {_fmt(a[6])}")
    return f"L {_fmt(ex)} {_fmt(ey)}"


def _near(p, q, tol):
    return abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol


def _build_chains(subpaths, tol):
    """Chuyển subpath -> "chain" các node để rebuild không bị hở.

    node = {"ids": set flat-index (khớp a23), "pt": (x,y), "inc": lệnh tới node}
    chain = {"nodes": [...], "loop": bool, "z": bool}

    - Subpath hở mà điểm đầu của nó trùng/gần điểm cuối subpath hở trước đó
      -> GỘP thành 1 chain (điểm nối được alias 2 index), để khi xoá anchor
      ở chỗ nối thì 2 bên vẫn được nối lại với nhau.
    - Chain có điểm đầu ~ điểm cuối (dù không có Z) -> coi là vòng kín:
      điểm cuối alias vào điểm đầu, xoá 1 trong 2 cũng nối vòng qua.
    - Subpath có Z -> vòng kín; đoạn khép (close_cmd hoặc đường thẳng Z)
      được lưu ở node[0]["inc"].
    """
    chains = []
    flat = 0
    for sp in subpaths:
        pts, inc = sp["points"], sp["incoming"]
        nodes = [{"ids": {flat + k}, "pt": pts[k], "inc": inc[k]}
                 for k in range(len(pts))]
        flat += len(pts)
        if not nodes:
            continue

        prev = chains[-1] if chains else None
        if (not sp["closed"] and prev is not None and not prev["z"]
                and _near(prev["nodes"][-1]["pt"], nodes[0]["pt"], tol)):
            prev["nodes"][-1]["ids"] |= nodes[0]["ids"]
            prev["nodes"].extend(nodes[1:])
        else:
            chains.append({"nodes": nodes, "loop": sp["closed"],
                           "z": sp["closed"], "close_cmd": sp.get("close_cmd")})

    for ch in chains:
        nd = ch["nodes"]
        if len(nd) > 2 and _near(nd[0]["pt"], nd[-1]["pt"], tol):
            # điểm cuối trùng/gần điểm đầu -> alias, đoạn tới nó là đoạn khép
            last = nd.pop()
            nd[0]["ids"] |= last["ids"]
            nd[0]["inc"] = last["inc"]
            ch["loop"] = True
        elif ch["loop"]:
            nd[0]["inc"] = ch["close_cmd"] or {"type": "Z"}
    return chains


def rebuild_d(subpaths, remove_flat, tol=None):
    """Rebuild chuỗi 'd' sau khi bỏ các anchor có FLAT-index trong remove_flat.

    remove_flat: set các point_index (flat theo toàn path, khớp a23).
    - anchor còn lại liền nhau -> giữ lệnh gốc.
    - có anchor bị xoá ở giữa (kể cả nhiều anchor liền nhau, hoặc vắt qua
      điểm đầu/cuối của vòng kín) -> nối 2 anchor còn lại bằng 'L'.
    tol: ngưỡng coi 2 điểm là trùng nhau (mặc định 1e-3 * đường chéo bbox).
    """
    if tol is None:
        all_pts = [p for sp in subpaths for p in sp["points"]]
        if all_pts:
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            diag = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5
        else:
            diag = 0.0
        tol = max(1e-6, 1e-3 * diag)

    d_parts = []
    for ch in _build_chains(subpaths, tol):
        nodes = ch["nodes"]
        n = len(nodes)
        kept = [k for k in range(n) if not (nodes[k]["ids"] & remove_flat)]
        if len(kept) < 2:
            continue      # còn 0/1 điểm -> không vẽ được gì

        x0, y0 = nodes[kept[0]]["pt"]
        seg = [f"M {_fmt(x0)} {_fmt(y0)}"]

        def link(prev_k, cur_k):
            ex, ey = nodes[cur_k]["pt"]
            cmd = nodes[cur_k]["inc"]
            if (prev_k + 1) % n == cur_k and cmd is not None and cmd["type"] != "Z":
                return _emit(cmd, ex, ey)          # liền nhau -> giữ lệnh gốc
            return f"L {_fmt(ex)} {_fmt(ey)}"      # có anchor bị xoá -> nối thẳng

        for j in range(1, len(kept)):
            seg.append(link(kept[j - 1], kept[j]))

        if ch["loop"]:
            # đoạn khép: anchor giữ cuối -> anchor giữ đầu (luôn nối, không hở)
            closing = link(kept[-1], kept[0])
            if not (ch["z"] and closing.startswith("L ")):
                seg.append(closing)    # Z tự vẽ đoạn thẳng nên chỉ cần thêm nếu cong
            if ch["z"]:
                seg.append("Z")

        d_parts.append(" ".join(seg))

    return " ".join(d_parts)


# ============================================================
#  XOÁ ANCHOR TRONG SVG
# ============================================================
def remove_anchors(svg_in, chosen, svg_out):
    """chosen: list dict {path_index, point_index, ...} (từ predict_anchor).
    Xoá các anchor đó, nối 2 bên bằng đường thẳng, ghi ra svg_out."""
    tree = ET.parse(svg_in)
    root = tree.getroot()
    path_els = [el for el in root.iter() if _localname(el.tag) == "path"]

    # gom point_index cần xoá theo path_index
    by_path = {}
    for r in chosen:
        by_path.setdefault(r["path_index"], set()).add(r["point_index"])

    n_removed = 0
    n_paths = 0
    for p_idx, el in enumerate(path_els):
        rm = by_path.get(p_idx)
        if not rm:
            continue
        subpaths = parse_path_segments(el.get("d", ""))
        total_pts = sum(len(sp["points"]) for sp in subpaths)
        new_d = rebuild_d(subpaths, rm)
        if new_d:
            el.set("d", new_d)
        else:
            # xoá hết -> bỏ luôn phần tử path
            parent = None
            for par in root.iter():
                if el in list(par):
                    parent = par
                    break
            if parent is not None:
                parent.remove(el)
        n_removed += len(rm)
        n_paths += 1
        print(f"  path {p_idx:>3d}: xoa {len(rm)} anchor / {total_pts} diem")

    ET.register_namespace("", SVG_NS)
    os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"\n{svg_in} -> {svg_out}  (xoa tong {n_removed} anchor tren {n_paths} path)")


def main(svg_in, model_path="anchor_detector_dl_2.pt", threshold=0.9, svg_out=None):
    if svg_out is None:
        svg_out = svg_in.replace(".svg", "_cleaned.svg")

    # 1) lay danh sach anchor can xoa tu model
    chosen = predict_anchor(svg_in, model_path, threshold)
    if not chosen:
        # khong co anchor -> GIU NGUYEN, copy file sang output
        import shutil
        os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
        shutil.copy(svg_in, svg_out)
        print(f"Khong co anchor nao duoc chon -> giu nguyen, copy sang {svg_out}")
        return

    # 2) xoa anchor + noi 2 ben bang duong thang
    print()
    remove_anchors(svg_in, chosen, svg_out)


