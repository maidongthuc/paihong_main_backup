from ultralytics import YOLO
import cairosvg
from PIL import Image
import io
import glob
import os
import tempfile
import threading

ckpt = "models/best_yolo.pt"
model = YOLO(ckpt)
_predict_lock = threading.Lock()   # YOLO.predict khong thread-safe -> moi lan 1 thread

def svg_to_png_with_size(svg_in, png_out, dpi=300):
    """Render SVG -> PNG ở dpi (đơn vị SVG = point, 1/72 inch), lưu file + in kích thước mm."""
    scale = dpi / 72.0   # SVG của bạn dùng user unit = point (1/72 inch)

    png = cairosvg.svg2png(url=svg_in, background_color="white", scale=scale)

    with open(png_out, "wb") as f:
        f.write(png)


def predict_yolo(path_svg):
    # file PNG tam rieng moi request (truoc day dung chung output/tmp.png)
    fd, tmp_png = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        svg_to_png_with_size(path_svg, tmp_png, dpi=72)
        with _predict_lock:
            result = model.predict(tmp_png, imgsz=224, verbose=False)
    finally:
        os.remove(tmp_png)
    probs = result[0].probs
    class_id = probs.top1                   
    return class_id
