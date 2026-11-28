import glob
import os
import sys
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.a8_extract_feature import process_svg   # tái dùng pipeline trích feature
from src import model_cache

# ---- phải trùng kiến trúc trong train_2.py ----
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
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)


def load_model(model_path, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model = PathScorer(len(ckpt["features"]), ckpt["hidden"], ckpt["dropout"]).to(device)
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


def path_index(path_id):
    """svg_100_p12 -> 12"""
    m = re.search(r"_p(\d+)$", path_id)
    return int(m.group(1)) if m else -1


def predict_svg(svg_file, model, ckpt, device, threshold):
    """Tra ve DataFrame: path_id, index, prob, chosen."""
    feats = process_svg(svg_file)
    if not feats:
        return None
    df = pd.DataFrame(feats)

    FEATURES = ckpt["features"]
    X = df[FEATURES].to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = (X - ckpt["mean"]) / ckpt["std"]         # chuẩn hóa đúng như lúc train

    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(X, device=device))).cpu().numpy()

    df = df[["svg_id", "path_id"]].copy()
    df["index"] = df["path_id"].map(path_index)
    df["prob"] = prob
    df["chosen"] = (df["prob"] >= threshold).astype(int)

    return df.sort_values("prob", ascending=False).reset_index(drop=True)


def predict_and_process(path_svg, model_path, threshold = 0.9):

    device = model_cache.DEVICE

    if not os.path.exists(model_path):
        sys.exit(f"Khong tim thay model '{model_path}'. Chay train_2.py truoc.")

    # lấy từ cache (load sẵn lúc khởi động; tự load lại nếu file vừa được train thay)
    model, ckpt = get_model(model_path)
    thr = threshold
    print(f"Predicting {path_svg} using model {model_path} with threshold={thr} ...")

    res = predict_svg(path_svg, model, ckpt, device, thr)
    name = os.path.basename(path_svg)

    chosen = res[res["chosen"] == 1].sort_values("index")
    idxs = chosen["index"].tolist()
    return idxs

if __name__ == "__main__":
    result = predict_and_process(
        path_svg="svg_11/svg_8_region_5.svg",
        model_path="path_selector_dl_line_error_3.pt",
        threshold=0.9,
    )
    print(f"Chosen path indexes: {result}")