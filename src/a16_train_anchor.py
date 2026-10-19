"""
a16_train_anchor.py — Deep learning (PyTorch) phát hiện anchor point "gai nhọn"
(label=1) trên dataset_3_labeled.csv.

Khác với train_2.py (phân loại mỗi PATH), ở đây mỗi hàng là 1 ANCHOR POINT trên
một polyline. Tọa độ (x,y) thô gần như vô nghĩa với model, nên ta TỰ SINH FEATURE
HÌNH HỌC quanh mỗi điểm trong polyline của nó (nhóm theo file + path_index, xếp
theo point_index):

  - Góc rẽ tại điểm (turn angle) ở nhiều tỉ lệ hàng xóm k = 1,2,3
  - Độ dài đoạn kề trước/sau (chuẩn hóa theo độ dài trung bình của path)
  - Độ "nhọn": 180 - |turn|  và cos của góc
  - Độ lồi ra ngoài: khoảng cách tới trọng tâm path so với 2 hàng xóm
  - Vị trí tương đối trong path, tổng số điểm, path đóng hay mở
  - Vị trí chuẩn hóa trong bbox của path

Bài toán mất cân bằng rất mạnh (852 / 152624 ~ 0.56%) -> dùng pos_weight trong
BCEWithLogitsLoss.

Chia 0.9 train / 0.1 test THEO FILE (GroupShuffleSplit) để không rò rỉ điểm cùng
một hình sang cả hai tập.

Cài đặt: xem hướng dẫn torch trong train_2.py.
Dùng:
    from src.a16_train_anchor import train_anchor
    train_anchor(path_csv="dataset_13_labeled.csv",
                 path_model_anchor="models/anchor_detector_dl_2.pt")

    # hoặc chạy trực tiếp:
    python -m src.a16_train_anchor dataset_13_labeled.csv models/anchor_detector_dl_2.pt
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve


# ============================================================
# SINH FEATURE HÌNH HỌC THEO TỪNG POLYLINE
# ============================================================
def _turn_angle(prev_p, p, next_p):
    """Góc rẽ (độ) tại p, khoảng [0,180]. Càng lớn càng nhọn/quặt ngược."""
    d1 = p - prev_p
    d2 = next_p - p
    n1 = np.linalg.norm(d1, axis=-1)
    n2 = np.linalg.norm(d2, axis=-1)
    cross = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    dot = d1[..., 0] * d2[..., 0] + d1[..., 1] * d2[..., 1]
    ang = np.degrees(np.arctan2(cross, dot))     # (-180,180], có dấu
    bad = (n1 == 0) | (n2 == 0)
    ang = np.where(bad, 0.0, ang)
    return ang


def build_features_for_path(pts, closed):
    """
    pts: (n,2) toa do anchor theo thu tu.
    Tra ve (feat (n,F), feat_names) cho tung diem trong path.
    """
    n = len(pts)
    P = np.asarray(pts, dtype=np.float64)
    feats = {}

    centroid = P.mean(axis=0)
    d_cent = np.linalg.norm(P - centroid, axis=1)          # khoang cach toi trong tam
    # bbox path
    mn = P.min(axis=0); mx = P.max(axis=0)
    span = np.maximum(mx - mn, 1e-9)
    diag = float(np.linalg.norm(mx - mn)) + 1e-9

    # do dai doan giua cac diem lien tiep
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

    # --- goc re + do nhon o nhieu ti le hang xom ---
    for k in (1, 2, 3):
        ip = idx_prev(k); inx = idx_next(k)
        ang = _turn_angle(P[ip], P, P[inx])          # co dau
        absang = np.abs(ang)
        # diem bien cua path ho: khong du hang xom -> goc = 0
        if not closed:
            valid = (np.arange(n) - k >= 0) & (np.arange(n) + k < n)
            ang = np.where(valid, ang, 0.0)
            absang = np.where(valid, absang, 0.0)
        feats[f"turn_abs_k{k}"] = absang               # 0..180
        feats[f"sharp_k{k}"] = 180.0 - absang          # cang lon cang gan thang
        feats[f"turn_sign_k{k}"] = np.sign(ang)
        feats[f"cos_turn_k{k}"] = np.cos(np.radians(absang))

    # --- do dai doan ke (chuan hoa) ---
    seg_prev = np.zeros(n); seg_next = np.zeros(n)
    if n > 1:
        # khoang cach toi hang xom truoc/sau (k=1)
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

    # --- do loi ra ngoai so voi hang xom (k=1) ---
    ip = idx_prev(1); inx = idx_next(1)
    feats["dcent_norm"] = d_cent / diag
    feats["dcent_vs_prev"] = (d_cent - d_cent[ip]) / diag
    feats["dcent_vs_next"] = (d_cent - d_cent[inx]) / diag
    feats["is_local_far"] = ((d_cent >= d_cent[ip]) & (d_cent >= d_cent[inx])).astype(np.float64)

    # --- vi tri / boi canh path ---
    order = np.arange(n)
    feats["pos_rel"] = order / max(n - 1, 1)                 # 0..1 doc theo path
    feats["is_endpoint"] = ((order == 0) | (order == n - 1)).astype(np.float64) * (0.0 if closed else 1.0)
    feats["n_pts_log"] = np.full(n, np.log1p(n))
    feats["closed"] = np.full(n, 1.0 if closed else 0.0)

    # --- vi tri chuan hoa trong bbox ---
    feats["x_bbox"] = (P[:, 0] - mn[0]) / span[0]
    feats["y_bbox"] = (P[:, 1] - mn[1]) / span[1]

    names = list(feats.keys())
    mat = np.stack([feats[k_] for k_ in names], axis=1).astype(np.float32)
    return mat, names


def build_all_features(df):
    """Duyet tung (file, path_index), sinh feature, gan lai theo index goc."""
    feat_names = None
    feat_blocks = []
    row_index = []
    grp = df.groupby(["file", "path_index"], sort=False)
    for _, g in grp:
        pts = g[["x", "y"]].to_numpy(dtype=np.float64)
        closed = bool(int(g["closed"].iloc[0])) if "closed" in g else False
        mat, names = build_features_for_path(pts, closed)
        if feat_names is None:
            feat_names = names
        feat_blocks.append(mat)
        row_index.append(g.index.to_numpy())
    X = np.concatenate(feat_blocks, axis=0)
    idx = np.concatenate(row_index, axis=0)
    # sap xep lai ve dung thu tu df
    order = np.argsort(idx)
    X = X[order]
    return X, feat_names


# ============================================================
# MÔ HÌNH MLP RESIDUAL (nhu train_2.py)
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


# ============================================================
# METRIC THEO NHÓM (path co label): hit@1, recall@k
# ============================================================
def group_metrics(dframe, scores):
    d = dframe[["file", "path_index", "label"]].copy()
    d["gid"] = d["file"] + "#" + d["path_index"].astype(str)
    d["score"] = scores
    has_pos = d.groupby("gid")["label"].transform("max") == 1
    dp = d[has_pos]
    out = {}
    if dp.empty:
        return {"hit@1": float("nan"), "recall@1": float("nan"),
                "recall@2": float("nan"), "recall@3": float("nan"),
                "n_groups_with_pos": 0}
    top1 = dp.loc[dp.groupby("gid")["score"].idxmax()]
    out["hit@1"] = float((top1["label"] == 1).mean())
    for k in (1, 2, 3):
        def rk(g):
            return int(g.nlargest(k, "score")["label"].sum() > 0)
        r = dp.groupby("gid", group_keys=False).apply(rk, include_groups=False)
        out[f"recall@{k}"] = float(r.mean())
    out["n_groups_with_pos"] = int(dp["gid"].nunique())
    return out


def train_anchor(path_csv, path_model_anchor,
                 seed=42,
                 test_size=0.1,                # 0.9 train / 0.1 test
                 epochs=200,
                 batch_size=4096,
                 lr=1e-3,
                 weight_decay=1e-5,
                 hidden=(256, 256, 128, 64),
                 dropout=0.3,
                 patience=25):                 # early stopping theo PR-AUC test
    """Huấn luyện AnchorScorer từ `path_csv` và lưu checkpoint vào `path_model_anchor`.

    Args:
        path_csv: file CSV gồm cột file, path_index, point_index, x, y, label
            (+ closed nếu có).
        path_model_anchor: đường dẫn file .pt để lưu model.
        (còn lại): siêu tham số huấn luyện.

    Returns:
        dict kết quả test: path_model, pr_auc, roc_auc, threshold, precision,
        recall, f1, hit@1, recall@1, recall@2, recall@3.
    """
    hidden = list(hidden)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ============================================================
    # 1) NẠP DỮ LIỆU
    # ============================================================
    df = pd.read_csv(path_csv)
    # đảm bảo đúng thứ tự điểm trong mỗi polyline
    df = df.sort_values(["file", "path_index", "point_index"]).reset_index(drop=True)
    print(f"Nap {len(df)} diem tu {df['file'].nunique()} file, "
          f"{df.groupby(['file','path_index']).ngroups} path")

    # ============================================================
    # 2) SINH FEATURE
    # ============================================================
    print("Sinh feature hinh hoc ...")
    X_all, features = build_all_features(df)
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)
    y_all = df["label"].to_numpy(dtype=np.float32)
    groups = df["file"].astype(str).to_numpy()
    print(f"Feature: {len(features)} chieu -> {features}")

    # ============================================================
    # 3) CHIA 0.9 / 0.1 THEO FILE
    # ============================================================
    if len(set(groups)) < 2:
        # chi co 1 file -> khong chia duoc theo nhom: train & test tren cung du lieu
        print("[WARN] Database chi co 1 file -> test = train (ket qua test se bi lac quan).")
        train_idx = test_idx = np.arange(len(df))
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X_all, y_all, groups=groups))

    train_files = sorted(set(groups[train_idx]))
    test_files = sorted(set(groups[test_idx]))
    print(f"\nTrain: {len(train_files)} file | Test: {len(test_files)} file")
    print("--- File trong tap test ---")
    print(", ".join(test_files) + "\n")

    # ============================================================
    # 4) CHUẨN HÓA (fit tren train)
    # ============================================================
    Xtr_raw = X_all[train_idx]; Xte_raw = X_all[test_idx]
    mean = Xtr_raw.mean(axis=0)
    std = Xtr_raw.std(axis=0)
    std[std == 0] = 1.0

    X_train = (Xtr_raw - mean) / std
    X_test = (Xte_raw - mean) / std
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    Xtr = torch.tensor(X_train, device=device)
    ytr = torch.tensor(y_train, device=device)
    Xte = torch.tensor(X_test, device=device)

    # de tinh metric theo nhom cho tap test
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # ============================================================
    # 5) KHỞI TẠO MÔ HÌNH
    # ============================================================
    model = AnchorScorer(len(features), hidden, dropout).to(device)

    n_pos = float((y_train == 1).sum())
    n_neg = float((y_train == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    print(f"\ntrain: {int(n_pos)} duong / {int(n_neg)} am  -> pos_weight={pos_weight.item():.1f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ============================================================
    # 6) HUẤN LUYỆN
    # ============================================================
    n = Xtr.shape[0]
    best_ap = -1.0
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if idx.numel() < 2:
                continue   # BatchNorm khong chay duoc voi batch 1 mau
            xb, yb = Xtr[idx], ytr[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        train_loss = total_loss / n
        scheduler.step()

        model.eval()
        with torch.no_grad():
            test_prob = torch.sigmoid(model(Xte)).cpu().numpy()
        ap = average_precision_score(y_test, test_prob)

        if epoch % 10 == 0 or epoch == 1:
            gm = group_metrics(test_df, test_prob)
            print(f"epoch {epoch:3d} | loss {train_loss:.4f} | PR-AUC {ap:.4f} "
                  f"| hit@1 {gm['hit@1']:.3f} | recall@2 {gm['recall@2']:.3f}")

        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping tai epoch {epoch} (PR-AUC tot nhat {best_ap:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # ============================================================
    # 7) ĐÁNH GIÁ CUỐI
    # ============================================================
    model.eval()
    with torch.no_grad():
        test_prob = torch.sigmoid(model(Xte)).cpu().numpy()

    gm = group_metrics(test_df, test_prob)
    ap = average_precision_score(y_test, test_prob)
    try:
        auc = roc_auc_score(y_test, test_prob)
    except ValueError:
        auc = float("nan")

    print("\n=== KET QUA TEST (0.1) ===")
    print(f"PR-AUC (average precision): {ap:.4f}")
    print(f"ROC-AUC:                    {auc:.4f}")
    print(f"so path co diem dung:       {gm['n_groups_with_pos']}")
    print(f"hit@1:    {gm['hit@1']:.3f}")
    print(f"recall@1: {gm['recall@1']:.3f}")
    print(f"recall@2: {gm['recall@2']:.3f}")
    print(f"recall@3: {gm['recall@3']:.3f}")


    # nguong theo F1 tren tap test (tham khao)
    prec, rec, thr = precision_recall_curve(y_test, test_prob)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    best_i = int(np.nanargmax(f1s))
    best_thr = float(thr[best_i]) if best_i < len(thr) else 0.5
    print(f"\nNguong F1 tot nhat ~ {best_thr:.3f} "
          f"(P={prec[best_i]:.3f} R={rec[best_i]:.3f} F1={f1s[best_i]:.3f})")

    # ============================================================
    # 8) LƯU MODEL + THAM SỐ
    # ============================================================
    torch.save({
        "state_dict": model.state_dict(),
        "features": features,
        "mean": mean,
        "std": std,
        "hidden": hidden,
        "dropout": dropout,
        "best_threshold": best_thr,
    }, path_model_anchor)

    return {
        "path_model": os.path.abspath(path_model_anchor),
        "pr_auc": float(ap),
        "roc_auc": float(auc),
        "threshold": best_thr,
        "precision": float(prec[best_i]),
        "recall": float(rec[best_i]),
        "f1": float(f1s[best_i]),
        "hit@1": gm["hit@1"],
        "recall@1": gm["recall@1"],
        "recall@2": gm["recall@2"],
        "recall@3": gm["recall@3"],
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m src.a16_train_anchor <path_csv> <path_model_anchor.pt>")
    train_anchor(path_csv=sys.argv[1], path_model_anchor=sys.argv[2])
