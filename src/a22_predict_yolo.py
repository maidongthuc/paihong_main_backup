from ultralytics import YOLO
import cairosvg
from pathlib import Path
from PIL import Image
import io
import glob
import os
import tempfile
import threading

try:
    from src import model_cache
except ImportError:          # chạy trực tiếp trong thư mục src
    import model_cache

ckpt = "models/best_yolo.pt"
_predict_lock = threading.Lock()   # YOLO.predict khong thread-safe -> moi lan 1 thread


def get_model(path=ckpt):
    """YOLO từ cache dùng chung (tự load lại nếu file .pt bị thay)."""
    return model_cache.get(path, YOLO)


def warmup(path=ckpt):
    """Load vào cache + predict thử 1 ảnh trắng (khởi tạo CUDA trước khi có request)."""
    model = get_model(path)
    with _predict_lock:
        model.predict(Image.new("RGB", (224, 224), "white"), imgsz=224, verbose=False)

def svg_to_png_with_size(svg_in, png_out, dpi=300):
    """Render SVG -> PNG ở dpi (đơn vị SVG = point, 1/72 inch), lưu file + in kích thước mm."""
    scale = dpi / 72.0   # SVG của bạn dùng user unit = point (1/72 inch)

    png = cairosvg.svg2png(url=Path(svg_in).resolve().as_uri(),  # as_uri() escapes "#", "&", non-ASCII
                            background_color="white", scale=scale)

    with open(png_out, "wb") as f:
        f.write(png)


def predict_yolo(path_svg):
    # file PNG tam rieng moi request (truoc day dung chung output/tmp.png)
    fd, tmp_png = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        svg_to_png_with_size(path_svg, tmp_png, dpi=72)
        model = get_model()
        with _predict_lock:
            result = model.predict(tmp_png, imgsz=224, verbose=False)
    finally:
        os.remove(tmp_png)
    probs = result[0].probs
    class_id = probs.top1                   
    return class_id
