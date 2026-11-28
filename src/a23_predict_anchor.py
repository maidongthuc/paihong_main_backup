"""
a17_predict_anchor.py — Suy luan anchor "gai nhon" bang model da train
(anchor_detector_dl.pt tu a16_train_anchor.py).

Truyen vao 1 file .svg (hoac thu muc chua .svg) -> tra ve thong tin tung anchor
duoc du doan la label=1: file, path_index, point_index, x, y, prob.

Feature sinh y het a16 (copy build_features_for_path, KHONG import a16 nen
KHONG kich hoat train). Anchor point duoc
parse tu path 'd' theo cung cach detect_anchors / a13 (giu diem cuoi moi lenh),
nen path_index + point_index tra ve khop voi he thong danh so cua ban.

Cach dung:
    python a17_predict_anchor.py                 # dung TARGET ben duoi
    python a17_predict_anchor.py input.svg
    python a17_predict_anchor.py thu_muc_svg  0.5 # them nguong tuy chon
"""

import os
import re
import sys
import glob
import math
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn as nn

try:
    from src import model_cache
except ImportError:          # chạy trực tiếp trong thư mục src
    import model_cache

SVG_NS = "http://www.w3.org/2000/svg"


# ============================================================
#  parse path 'd' -> anchor points (khop a13 / detect_anchors)
# ============================================================
_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_PARAMS = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7, "Z": 0}


def parse_path_anchors(d):
    """Tra ve (points, closed): points la list (x,y) anchor, closed = path co Z.
    Gop moi subpath thanh 1 list (du lieu thuc te chi co 1 subpath/path)."""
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
            if cur is None:
                new_sub(cx, cy)
            else:
                cur["points"].append((cx, cy))
        elif up == "V":
            y = args[0]
            y = cy + y if rel else y
            cy = y
            if cur is None:
                new_sub(cx, cy)
            else:
                cur["points"].append((cx, cy))
        else:
            ex, ey = args[-2], args[-1]
            if rel:
                ex, ey = cx + ex, cy + ey
            cx, cy = ex, ey
            if cur is None:
                new_sub(ex, ey)
            else:
                cur["points"].append((ex, ey))

    # closed + diem dau/cuoi trung -> bo diem cuoi (khop a13)
    for sp in subpaths:
        pts = sp["points"]
        if sp["closed"] and len(pts) > 1 and \
           abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
            pts.pop()

    flat = []
    closed_any = False
    for sp in subpaths:
        flat.extend(sp["points"])
        closed_any = closed_any or sp["closed"]
    return flat, closed_any


def _localname(tag):
    return tag.split("}", 1)[-1] if "}" in tag else tag


# ============================================================
#  SINH FEATURE HINH HOC (copy nguyen tu a16 de dam bao khop)
# ============================================================
def _turn_angle(prev_p, p, next_p):
    """Goc re (do) tai p. Co dau, (-180,180]."""
    d1 = p - prev_p
    d2 = next_p - p
    n1 = np.linalg.norm(d1, axis=-1)
    n2 = np.linalg.norm(d2, axis=-1)
    cross = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    dot = d1[..., 0] * d2[..., 0] + d1[..., 1] * d2[..., 1]
    ang = np.degrees(np.arctan2(cross, dot))
    bad = (n1 == 0) | (n2 == 0)
    ang = np.where(bad, 0.0, ang)
    return ang


def build_features_for_path(pts, closed):
    """pts: (n,2) toa do anchor theo thu tu. Tra ve (feat (n,F), feat_names)."""
    n = len(pts)
    P = np.asarray(pts, dtype=np.float64)
    feats = {}

    centroid = P.mean(axis=0)
    d_cent = np.linalg.norm(P - centroid, axis=1)
    mn = P.min(axis=0); mx = P.max(axis=0)
    span = np.maximum(mx - mn, 1e-9)
    diag = float(np.linalg.norm(mx - mn)) + 1e-9

    seg = np.linalg.norm(np.diff(P, axis=0), axis=1) if n > 1 else np.array([])
    mean_seg = float(seg.mean()) if seg.size else 1.0
    mean_seg = max(mean_seg, 1e-9)

    def idx_prev(k):
        if closed:
            return (np.arange(n) - k) % n
        return np.clip(np.arange(n) - k, 0, n - 1)

    def idx_next(k):
        if closed:
            return (np.arange(n) + k) % n
        return np.clip(np.arange(n) + k, 0, n - 1)

    # goc re + do nhon o nhieu ti le hang xom
    for k in (1, 2, 3):
        ip = idx_prev(k); inx = idx_next(k)
        ang = _turn_angle(P[ip], P, P[inx])
        absang = np.abs(ang)
        if not closed:
            valid = (np.arange(n) - k >= 0) & (np.arange(n) + k < n)
            ang = np.where(valid, ang, 0.0)
            absang = np.where(valid, absang, 0.0)
        feats[f"turn_abs_k{k}"] = absang
        feats[f"sharp_k{k}"] = 180.0 - absang
        feats[f"turn_sign_k{k}"] = np.sign(ang)
        feats[f"cos_turn_k{k}"] = np.cos(np.radians(absang))

    # do dai doan ke (chuan hoa)
    seg_prev = np.zeros(n); seg_next = np.zeros(n)
    if n > 1:
        ip = idx_prev(1); inx = idx_next(1)
        seg_prev = np.linalg.norm(P - P[ip], axis=1)
        seg_next = np.linalg.norm(P[inx] - P, axis=1)
        if not closed:
            seg_prev[0] = 0.0
            seg_next[-1] = 0.0
    feats["seg_prev_norm"] = seg_prev / mean_seg
    feats["seg_next_norm"] = seg_next / mean_seg
    feats["seg_min_norm"] = np.minimum(seg_prev, seg_next) / mean_seg
    feats["seg_ratio"] = np.minimum(seg_prev, seg_next) / (np.maximum(seg_prev, seg_next) + 1e-9)

    # do loi ra ngoai so voi hang xom (k=1)
    ip = idx_prev(1); inx = idx_next(1)
    feats["dcent_norm"] = d_cent / diag
    feats["dcent_vs_prev"] = (d_cent - d_cent[ip]) / diag
    feats["dcent_vs_next"] = (d_cent - d_cent[inx]) / diag
    feats["is_local_far"] = ((d_cent >= d_cent[ip]) & (d_cent >= d_cent[inx])).astype(np.float64)

    # vi tri / boi canh path
    order = np.arange(n)
    feats["pos_rel"] = order / max(n - 1, 1)
    feats["is_endpoint"] = ((order == 0) | (order == n - 1)).astype(np.float64) * (0.0 if closed else 1.0)
    feats["n_pts_log"] = np.full(n, np.log1p(n))
    feats["closed"] = np.full(n, 1.0 if closed else 0.0)

    # vi tri chuan hoa trong bbox
    feats["x_bbox"] = (P[:, 0] - mn[0]) / span[0]
    feats["y_bbox"] = (P[:, 1] - mn[1]) / span[1]

    names = list(feats.keys())
    mat = np.stack([feats[k_] for k_ in names], axis=1).astype(np.float32)
    return mat, names


# ============================================================
#  MODEL (khop a16)
# ============================================================
class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
        )
        self.skip = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.block(x) + self.skip(x))


class AnchorScorer(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        blocks = []
        d = in_dim
        for h in hidden:
            blocks.append(ResidualBlock(d, h, dropout))
            d = h
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)


def load_model(model_path, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model = AnchorScorer(len(ckpt["features"]), ckpt["hidden"], ckpt["dropout"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def get_model(model_path):
    """(model, ckpt) từ cache dùng chung."""
    return model_cache.get(model_path, lambda p: load_model(p, model_cache.DEVICE))


def warmup(model_path):
    """Load vào cache + chạy thử 1 lần (khởi tạo CUDA kernel trước khi có request)."""
    model, ckpt = get_model(model_path)
    with torch.no_grad():
        model(torch.zeros(1, len(ckpt["features"]), device=model_cache.DEVICE))


# ============================================================
#  SUY LUAN CHO 1 SVG
# ============================================================
def predict_svg(svg_file, model, ckpt, device, threshold):
    """
    Tra ve list dict cho MOI anchor:
        {file, path_index, point_index, x, y, prob, chosen}
    (path <2 diem bi bo qua, khop cach xu ly luc train a16)
    """
    tree = ET.parse(svg_file)
    root = tree.getroot()
    path_els = [el for el in root.iter() if _localname(el.tag) == "path"]

    FEATURES = ckpt["features"]
    feat_index = {name: k for k, name in enumerate(FEATURES)}

    rows = []          # metadata cho tung diem
    feat_rows = []     # vector feature tuong ung

    for p_idx, el in enumerate(path_els):
        pts, closed = parse_path_anchors(el.get("d", ""))
        if len(pts) < 2:          # khop a16: chi bo path suy bien (<2 diem)
            continue
        mat, names = build_features_for_path(pts, closed)
        # sap xep cot theo dung thu tu feature luc train (phong khi khac)
        col = np.array([feat_index[nm] for nm in names])
        remap = np.zeros_like(col)
        remap[col] = np.arange(len(col))
        mat = mat[:, remap]

        for pt_idx, (x, y) in enumerate(pts):
            rows.append({"file": os.path.basename(svg_file),
                         "path_index": p_idx, "point_index": pt_idx,
                         "x": x, "y": y})
            feat_rows.append(mat[pt_idx])

    if not feat_rows:
        return []

    X = np.stack(feat_rows).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = (X - ckpt["mean"]) / ckpt["std"]

    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(X, device=device))).cpu().numpy()

    for r, pr in zip(rows, prob):
        r["prob"] = float(pr)
        r["chosen"] = int(pr >= threshold)
    return rows

def predict_anchor(path_svg, model_path, threshold = 0.9):
    device = model_cache.DEVICE

    if not os.path.exists(model_path):
        sys.exit(f"Khong tim thay model '{model_path}'. Chay a16_train_anchor.py truoc.")

    # lấy từ cache (load sẵn lúc khởi động; tự load lại nếu file vừa được train thay)
    model, ckpt = get_model(model_path)
    thr = threshold

    res = predict_svg(path_svg, model, ckpt, device, thr)
    name = os.path.basename(path_svg)
    chosen = [r for r in res if r["chosen"]]
    chosen.sort(key=lambda r: -r["prob"])
    print(f"\n{name}: {len(res)} anchor xet, {len(chosen)} duoc chon (prob >= {thr:.3f})")
    for r in chosen:
        print(f"  path {r['path_index']:>3d} · pt {r['point_index']:>3d} "
              f"| prob={r['prob']:.3f} | ({r['x']:.2f}, {r['y']:.2f})")

    # Tra ve day du thong tin tung anchor de frontend danh dau (path_index, point_index, x, y, prob)
    return chosen


if __name__ == "__main__":
    predict_anchor("svg_15/svg_52_region_10.svg"  , "anchor_detector_dl_2.pt", 0.9)