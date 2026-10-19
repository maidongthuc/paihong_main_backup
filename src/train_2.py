"""
train_2.py — Deep learning (PyTorch) chọn path trong mỗi SVG.

Cách tiếp cận: PHÂN LOẠI NHỊ PHÂN mỗi path.
- Mỗi hàng = 1 path với các feature (bbox, length, area, ...).
- Model (MLP) dự đoán xác suất path đó là path cần chọn (label=1).
- Dữ liệu mất cân bằng mạnh (~1% dương) -> dùng pos_weight trong BCE loss.
- Khi suy luận: CHỌN MỌI path có xác suất >= ngưỡng (nhiều path/SVG),
  ngưỡng được dò tối ưu theo F1 trên tập valid và lưu vào checkpoint.

So với train.py (LightGBM ranking):
- Ở đây mỗi path được chấm điểm độc lập -> xử lý tự nhiên SVG có nhiều
  path đúng, và có thể "không chọn gì" nếu mọi xác suất đều dưới ngưỡng.

Cài đặt PyTorch cho máy GB10 / CUDA 13 (ARM64 + Blackwell):
    # Kiểm tra kênh phù hợp; GB10 thường cần bản CUDA 13 hoặc nightly:
    pip install torch --index-url https://download.pytorch.org/whl/cu130
    # nếu bản trên chưa có wheel cho sm_121/GB10, thử nightly:
    # pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu130
    pip install pandas scikit-learn numpy

Dùng:
    from src.train_2 import train
    train(path_database="dataset_16.csv", path_model="path_selector.pt")

    # hoặc chạy trực tiếp:
    python -m src.train_2 dataset_16.csv path_selector.pt
"""

import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score


# ============================================================
# MÔ HÌNH MLP
# ============================================================
class ResidualBlock(nn.Module):
    """Khối residual: giữ gradient ổn định khi mạng sâu hơn.
    Nếu in_dim != out_dim thì dùng linear projection cho nhánh skip."""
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


class PathScorer(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        blocks = []
        d = in_dim
        for h in hidden:
            blocks.append(ResidualBlock(d, h, dropout))
            d = h
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Linear(d, 1)        # 1 logit / path

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)     # (N,)



# ============================================================
# HÀM ĐÁNH GIÁ THEO NGƯỠNG (precision / recall / F1, nhiều path/SVG)
# ============================================================
def threshold_metrics(y_true, prob, thr):
    """Precision / Recall / F1 trên TỪNG path theo ngưỡng thr.

    Bài toán nhiều path đúng / SVG: coi mỗi path là 1 dự đoán độc lập
    (chọn nếu prob >= thr), rồi tính precision/recall/F1 toàn cục.
    """
    pred = (prob >= thr).astype(np.int32)
    y = y_true.astype(np.int32)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"threshold": thr, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "n_pred": int(pred.sum())}


def best_threshold_by_f1(y_true, prob, n_steps=200):
    """Dò ngưỡng cho F1 lớn nhất trên tập valid (quét đều 0..1)."""
    best = {"f1": -1.0, "threshold": 0.5}
    for t in np.linspace(0.0, 1.0, n_steps + 1):
        m = threshold_metrics(y_true, prob, float(t))
        if m["f1"] > best["f1"]:
            best = m
    return best


def per_svg_recall(dframe, prob, thr):
    """Trung bình theo SVG: tỉ lệ path đúng được bắt (macro-recall).

    Với mỗi SVG có >=1 path đúng: recall_svg = (#path đúng có prob>=thr) /
    (#path đúng). Trả về trung bình các recall_svg -> phản ánh việc bắt
    ĐỦ nhiều path đúng thay vì chỉ 1 path top-1.
    """
    d = dframe[["svg_id", "label"]].copy()
    d["pred"] = (prob >= thr).astype(np.int32)
    d = d[d.groupby("svg_id")["label"].transform("max") == 1]  # SVG có positive
    if d.empty:
        return 0.0, 0
    def rec(g):
        pos = (g["label"] == 1)
        return float((g.loc[pos, "pred"] == 1).sum()) / float(pos.sum())
    r = d.groupby("svg_id", group_keys=False).apply(rec, include_groups=False)
    return float(r.mean()), int(d["svg_id"].nunique())


def train(path_database, path_model,
          seed=42,
          test_size=0.1,
          epochs=200,
          batch_size=2048,
          lr=1e-3,
          weight_decay=1e-5,
          hidden=(256, 256, 128, 64),   # sâu/rộng hơn để học tốt hơn
          dropout=0.3,                  # tăng dropout để bù độ phức tạp
          patience=25):                 # early stopping theo PR-AUC valid
    """Huấn luyện PathScorer từ CSV `path_database` và lưu checkpoint vào `path_model`.

    Args:
        path_database: file CSV, gồm cột svg_id, path_id, label + các cột feature.
        path_model: đường dẫn file .pt để lưu model.
        (còn lại): siêu tham số huấn luyện.

    Returns:
        dict kết quả valid: path_model, pr_auc, roc_auc, threshold, precision,
        recall, f1, macro_recall.
    """
    hidden = list(hidden)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ============================================================
    # 1) NẠP DỮ LIỆU + CHIA THEO NHÓM (svg_id)
    # ============================================================
    df = pd.read_csv(path_database)
    features = [c for c in df.columns if c not in ("svg_id", "path_id", "label")]

    if df["svg_id"].nunique() < 2:
        # chi co 1 SVG -> khong chia duoc theo nhom: train & valid tren cung du lieu
        print("[WARN] Database chi co 1 SVG -> valid = train (ket qua valid se bi lac quan).")
        train_df = df.reset_index(drop=True)
        valid_df = df.reset_index(drop=True)
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, valid_idx = next(splitter.split(df, groups=df["svg_id"]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        valid_df = df.iloc[valid_idx].reset_index(drop=True)

    # in ra cac SVG thuoc tap valid
    valid_svgs = sorted((str(s) for s in valid_df["svg_id"].unique()),
                        key=lambda s: [int(t) if t.isdigit() else t
                                       for t in re.split(r"(\d+)", s)])
    print(f"\nTrain: {train_df['svg_id'].nunique()} SVG | "
          f"Valid: {len(valid_svgs)} SVG")
    print("--- Cac SVG trong tap valid ---")
    print(", ".join(valid_svgs) + "\n")

    # ============================================================
    # 2) CHUẨN HÓA FEATURE (chỉ fit trên train để tránh rò rỉ)
    # ============================================================
    X_train_raw = train_df[features].to_numpy(dtype=np.float32)
    X_valid_raw = valid_df[features].to_numpy(dtype=np.float32)

    # thay NaN/inf bằng số hữu hạn trước khi chuẩn hóa
    X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_valid_raw = np.nan_to_num(X_valid_raw, nan=0.0, posinf=0.0, neginf=0.0)

    mean = X_train_raw.mean(axis=0)
    std  = X_train_raw.std(axis=0)
    std[std == 0] = 1.0                       # tránh chia 0 với cột hằng

    X_train = (X_train_raw - mean) / std
    X_valid = (X_valid_raw - mean) / std

    y_train = train_df["label"].to_numpy(dtype=np.float32)
    y_valid = valid_df["label"].to_numpy(dtype=np.float32)

    # tensor
    Xtr = torch.tensor(X_train, device=device)
    ytr = torch.tensor(y_train, device=device)
    Xva = torch.tensor(X_valid, device=device)
    yva = torch.tensor(y_valid, device=device)

    # ============================================================
    # 3) KHỞI TẠO MÔ HÌNH
    # ============================================================
    model = PathScorer(len(features), hidden, dropout).to(device)

    # pos_weight = neg/pos để bù mất cân bằng lớp
    n_pos = float((y_train == 1).sum())
    n_neg = float((y_train == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    print(f"train: {int(n_pos)} duong / {int(n_neg)} am  -> pos_weight={pos_weight.item():.1f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # cosine annealing: giảm dần LR theo epoch giúp mạng sâu hội tụ ổn định hơn
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ============================================================
    # 5) HUẤN LUYỆN (mini-batch + early stopping theo PR-AUC)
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
        scheduler.step()   # cập nhật learning rate theo cosine schedule

        # đánh giá trên valid
        model.eval()
        with torch.no_grad():
            val_logits = model(Xva)
            val_prob = torch.sigmoid(val_logits).cpu().numpy()
        ap = average_precision_score(y_valid, val_prob)    # PR-AUC (hợp cho mất cân bằng)

        if epoch % 10 == 0 or epoch == 1:
            bt = best_threshold_by_f1(y_valid, val_prob)
            print(f"epoch {epoch:3d} | loss {train_loss:.4f} | PR-AUC {ap:.4f} "
                  f"| best-F1 {bt['f1']:.3f} @thr {bt['threshold']:.2f} "
                  f"(P {bt['precision']:.3f} R {bt['recall']:.3f})")

        # early stopping
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping tai epoch {epoch} (PR-AUC tot nhat {best_ap:.4f})")
                break

    # nạp lại trạng thái tốt nhất
    if best_state is not None:
        model.load_state_dict(best_state)

    # ============================================================
    # 6) ĐÁNH GIÁ CUỐI + CHỌN PATH CHO MỖI SVG
    # ============================================================
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(Xva)).cpu().numpy()

    ap = average_precision_score(y_valid, val_prob)
    try:
        auc = roc_auc_score(y_valid, val_prob)
    except ValueError:
        auc = float("nan")

    # ngưỡng tối ưu theo F1 trên valid -> dùng để CHỌN path (nhiều path/SVG)
    best = best_threshold_by_f1(y_valid, val_prob)
    threshold = float(best["threshold"])
    m = threshold_metrics(y_valid, val_prob, threshold)
    macro_rec, n_pos_svg = per_svg_recall(valid_df, val_prob, threshold)

    print("\n=== KET QUA VALID ===")
    print(f"PR-AUC (average precision): {ap:.4f}")
    print(f"ROC-AUC:                    {auc:.4f}")
    print(f"nguong toi uu (F1):         {threshold:.3f}")
    print(f"precision:                  {m['precision']:.3f}")
    print(f"recall (toan cuc):          {m['recall']:.3f}")
    print(f"F1:                         {m['f1']:.3f}")
    print(f"TP {m['tp']} | FP {m['fp']} | FN {m['fn']} | tong chon {m['n_pred']}")
    print(f"macro-recall theo SVG:      {macro_rec:.3f}  ({n_pos_svg} SVG co path dung)")

    # CHỌN path theo ngưỡng: mọi path prob>=threshold (nhieu path / SVG)
    d = valid_df[["svg_id", "path_id", "label"]].copy()
    d["prob"] = val_prob
    d["chosen"] = (d["prob"] >= threshold).astype(int)
    picked = d[d["chosen"] == 1].sort_values(["svg_id", "prob"], ascending=[True, False])
    n_per_svg = picked.groupby("svg_id").size()
    print(f"\n--- So path duoc chon / SVG: trung binh {n_per_svg.mean():.2f}, "
          f"max {int(n_per_svg.max()) if len(n_per_svg) else 0} ---")
    print("--- Path duoc chon (tap valid, 20 dong dau) ---")
    print(picked[["svg_id", "path_id", "prob", "label"]].head(20).to_string(index=False))

    # ============================================================
    # 7) LƯU MODEL + THAM SỐ CHUẨN HÓA
    # ============================================================
    torch.save({
        "state_dict": model.state_dict(),
        "features": features,
        "mean": mean,
        "std": std,
        "hidden": hidden,
        "dropout": dropout,
        "best_threshold": threshold,   # nguong chon path luc suy luan
    }, path_model)

    return {
        "path_model": os.path.abspath(path_model),
        "pr_auc": float(ap),
        "roc_auc": float(auc),
        "threshold": threshold,
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "macro_recall": macro_rec,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m src.train_2 <path_database.csv> <path_model.pt>")
    train(path_database=sys.argv[1], path_model=sys.argv[2])
