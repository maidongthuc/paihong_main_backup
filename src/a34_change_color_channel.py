import numpy as np
from PIL import Image

# from src_2.calculate_size import calculate_pixel_value, svg_to_image_wh


def hex_to_rgb(color):
    """Chuyển '#RRGGBB' / '#RGB' -> (R, G, B). Nếu đã là tuple/list thì giữ nguyên."""
    if isinstance(color, (tuple, list)):
        return tuple(int(c) for c in color)
    s = color.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"Màu hex không hợp lệ: {color!r}")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def _otsu_threshold(values):
    """Tìm ngưỡng Otsu (0..255) để tách 1 mảng cường độ thành 2 nhóm."""
    hist = np.bincount(values.astype(np.uint8), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128
    prob = hist / total
    omega = np.cumsum(prob)               # trọng số nhóm nền (<= t)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom == 0] = np.nan            # tránh chia 0
    sigma_b = (mu_t * omega - mu) ** 2 / denom
    return int(np.nanargmax(sigma_b))


def change_color_channel_3(image_path, color, png_out=None,
                           white_thresh=245):
    """Đọc ảnh rồi gộp mọi nét (khác trắng) về 2 màu đậm/nhạt.

    - Nền trắng: giữ nguyên.
    - Nét NHẠT (sáng hơn ngưỡng Otsu): -> màu giữa trắng và `color`.
    - Nét ĐẬM (tối hơn ngưỡng Otsu):   -> đúng `color`.

    `image_path`: đường dẫn ảnh đầu vào.
    `color`: hex '#RRGGBB' hoặc tuple (R, G, B).
    `png_out`: nơi lưu; None = ghi đè lên `image_path`.
    `white_thresh`: pixel có min(R,G,B) >= ngưỡng này coi là nền trắng.
    """
    color = hex_to_rgb(color)
    if png_out is None:
        png_out = image_path

    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)

    # cường độ (luminance) từng pixel
    lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1]
           + 0.114 * arr[..., 2])

    # mặt nạ: nền trắng vs nét (khác trắng)
    is_white = arr.min(axis=2) >= white_thresh
    is_stroke = ~is_white

    out = arr.copy()

    stroke_lum = lum[is_stroke]
    if stroke_lum.size:
        # tách nét thành đậm/nhạt bằng Otsu trên độ sáng của các nét
        thresh = _otsu_threshold(stroke_lum)

        dark_rgb = np.array(color, dtype=np.uint8)
        # màu nhạt = trung điểm giữa trắng (255) và color
        light_rgb = ((np.array(color, dtype=np.uint16) + 255) // 2).astype(np.uint8)

        is_dark = is_stroke & (lum <= thresh)
        is_light = is_stroke & (lum > thresh)

        out[is_dark] = dark_rgb
        out[is_light] = light_rgb

    Image.fromarray(out, "RGB").save(png_out)
    return png_out


if __name__ == "__main__":
    change_color_channel_3("output_6/image_#000000_original.png", "#000000")
