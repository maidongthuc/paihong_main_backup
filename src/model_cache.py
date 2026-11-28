"""
Cache model trong RAM/GPU: load 1 lần, các request sau dùng lại.

- get(path, loader): trả model đã load. Mỗi lần gọi chỉ os.stat() file (~micro giây);
  nếu file .pt đã bị THAY (train xong -> os.replace) thì tự load lại bản mới.
  -> Mọi worker (uvicorn --workers N, mỗi worker 1 tiến trình riêng) đều tự nhận
     model mới ở request kế tiếp, không cần restart server.
- preload(): gọi lúc server khởi động để load sẵn + chạy thử 1 lần (warm-up CUDA).
- reload(path): ép load lại ngay (dùng sau khi train xong trong worker vừa train).
"""
import os
import threading

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_cache = {}                  # abspath -> (stamp, model)
_lock = threading.Lock()     # chỉ khoá khi load; đọc cache không khoá


def _stamp(path):
    """Dấu nhận biết file: os.replace tạo inode mới -> stamp đổi."""
    st = os.stat(path)
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def get(path, loader):
    """Trả model cho `path`, load bằng loader(abspath) nếu chưa có / file đã đổi."""
    key = os.path.abspath(path)
    stamp = _stamp(key)                      # FileNotFoundError nếu thiếu file
    entry = _cache.get(key)
    if entry is not None and entry[0] == stamp:
        return entry[1]
    with _lock:
        entry = _cache.get(key)
        if entry is not None and entry[0] == stamp:
            return entry[1]                  # thread khác vừa load xong
        model = loader(key)
        action = "reloaded (file changed)" if entry is not None else "loaded"
        _cache[key] = (stamp, model)
        print(f"[model_cache] pid {os.getpid()}: {action} {path}")
        return model


def reload(path, loader):
    """Bỏ cache của `path` rồi load lại ngay."""
    key = os.path.abspath(path)
    with _lock:
        _cache.pop(key, None)
    return get(path, loader)


def loaded():
    """Danh sách model đang nằm trong cache (để debug / health check)."""
    return sorted(_cache)
