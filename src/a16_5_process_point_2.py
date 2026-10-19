"""Phân tích các path trong SVG rồi VẼ chúng lên 1 ảnh raster.

- Đọc mọi <path> bằng svgelements: hiểu đủ lệnh M/L/H/V/C/S/Q/T/A/Z, toạ độ
  tương đối, cờ arc viết liền, và transform (matrix/translate/scale/rotate/skew)
  của path + các nhóm cha.
- Đường cong (C/S/Q/T/A) được LẤY MẪU DỌC THEO ĐƯỜNG CONG (mỗi bước < 1 pixel
  ảnh ra) thay vì nối thẳng giữa các anchor -> khớp hình dạng SVG gốc.
- Map khung SVG (viewBox) -> w_pixels x h_pixels (scale ngang/dọc có thể khác
  nhau, giống svg_to_image_wh với preserveAspectRatio="none") rồi vẽ nét 1px.
- Lưu ảnh PNG.
"""

import math
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from svgelements import Close, Line, Matrix, Move, Path

MAX_PX = 20000         # chặn ảnh quá lớn (an toàn)

STEP_PX = 0.5          # bước lấy mẫu dọc đường cong (pixel ảnh ra)


def mul(A, B):
    """Ghép 2 affine (a, b, c, d, e, f): áp dụng B trước rồi tới A."""
    a1, b1, c1, d1, e1, f1 = A
    a2, b2, c2, d2, e2, f2 = B
    return (a1 * a2 + c1 * b2, b1 * a2 + d1 * b2, a1 * c2 + c1 * d2, b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1)


def tf(s):
    """Chuỗi transform SVG -> affine (a, b, c, d, e, f). Hỗ trợ đủ
    matrix / translate / scale / rotate(a [cx cy]) / skewX / skewY."""
    if not s:
        return (1, 0, 0, 1, 0, 0)
    m = Matrix(s)
    return (m.a, m.b, m.c, m.d, m.e, m.f)


def matrix(el, par):
    """Transform tổng của el = transform các nhóm cha (từ gốc) ghép với của el."""
    m = (1, 0, 0, 1, 0, 0)
    chain = []
    while el is not None:
        chain.append(tf(el.get("transform")))
        el = par.get(el)
    for t in reversed(chain):
        m = mul(m, t)
    return m


def _sample_segment(seg, px_per_unit):
    """Các điểm (x, y) dọc 1 segment (không gồm điểm đầu), toạ độ trong path."""
    if isinstance(seg, (Line, Close)):
        return [(seg.end.x, seg.end.y)]
    length = seg.length(error=1e-4)
    n = max(1, min(20000, math.ceil(length * px_per_unit / STEP_PX)))
    t = np.linspace(0.0, 1.0, n + 1)[1:]
    pts = seg.npoint(t)
    return [(float(x), float(y)) for x, y in pts]


def all_polylines(root, sx=1.0, sy=1.0):
    """Trả về list polyline (toạ độ tuyệt đối trong khung SVG): mỗi subpath 1 list.

    sx, sy: scale khung SVG -> pixel, chỉ dùng để chọn mật độ lấy mẫu đường cong.
    """
    par = {c: p for p in root.iter() for c in p}
    lines = []
    for el in root.iter():
        if el.tag.split("}")[-1] != "path":
            continue
        d = el.get("d")
        if not d:
            continue
        m = matrix(el, par)
        # 1 đơn vị trong path ~ bao nhiêu pixel ảnh ra (ước lượng lớn nhất)
        px_per_unit = max(math.hypot(m[0], m[1]), math.hypot(m[2], m[3])) * max(sx, sy)

        subpaths = []
        poly = []
        for seg in Path(d):
            if isinstance(seg, Move):              # M/m -> bắt đầu subpath mới
                if poly:
                    subpaths.append(poly)
                poly = [(seg.end.x, seg.end.y)]
                continue
            if not poly:                           # path không bắt đầu bằng M (hiếm)
                poly = [(seg.start.x, seg.start.y)]
            poly.extend(_sample_segment(seg, px_per_unit))
        if poly:
            subpaths.append(poly)

        # áp transform của path (+ các nhóm cha)
        for poly in subpaths:
            lines.append([(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])
                          for x, y in poly])
    return lines


def svg_viewport(root):
    """(x0, y0, w, h) của khung SVG từ viewBox hoặc width/height."""
    vb = root.get("viewBox")
    if vb:
        v = [float(t) for t in re.split(r"[,\s]+", vb.strip()) if t]
        if len(v) == 4:
            return tuple(v)

    def num(s):
        if not s:
            return None
        mo = re.match(r"[-+]?[0-9]*\.?[0-9]+", s.strip())
        return float(mo.group()) if mo else None
    w = num(root.get("width")); h = num(root.get("height"))
    if w and h:
        return (0.0, 0.0, w, h)
    return None


def hex_to_rgb(color):
    """Chuyển màu hex '#RRGGBB' (hoặc '#RGB') sang tuple (R, G, B).

    Nếu `color` đã là tuple/list thì trả về nguyên trạng.
    """
    if isinstance(color, (tuple, list)):
        return tuple(color)
    s = color.lstrip("#")
    if len(s) == 3:            # dạng rút gọn #RGB -> #RRGGBB
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"Màu hex không hợp lệ: {color!r}")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def scale_points_to_image(svg_in, png_out, w_pixels, h_pixels,
                          radius=1, color="#000000", max_px=MAX_PX):
    """Vẽ các path của SVG (nét 1px) lên ảnh w_pixels x h_pixels.

    - Khung SVG (viewBox) được map sang pixel theo scale NGANG và DỌC khác nhau.
    - Đường cong được lấy mẫu dọc theo đường cong nên khớp hình SVG gốc.
    """
    color = hex_to_rgb(color)          # nhận '#RRGGBB' -> (R, G, B)

    tree = ET.parse(svg_in)
    root = tree.getroot()

    vp = svg_viewport(root)
    if vp is None:
        print(f"{svg_in}: không đọc được kích thước SVG.")
        return None
    x0, y0, w_unit, h_unit = vp

    w_px = max(1, round(w_pixels))
    h_px = max(1, round(h_pixels))
    if max(w_px, h_px) > max_px:
        print(f"  CẢNH BÁO: ảnh {w_px}x{h_px} vượt {max_px}px.")

    # scale bất đối xứng: khung SVG -> pixel
    sx = w_px / w_unit if w_unit else 1.0
    sy = h_px / h_unit if h_unit else 1.0

    polylines = all_polylines(root, sx, sy)
    n_pts = sum(len(pl) for pl in polylines)
    print(f"{svg_in}")
    print(f"  khung SVG unit: {w_unit:.2f} x {h_unit:.2f} (gốc {x0:.2f},{y0:.2f})")
    print(f"  scale x={sx:.4f} y={sy:.4f}  | subpath: {len(polylines)}  điểm: {n_pts}")

    img = Image.new("RGB", (w_px, h_px), "white")
    draw = ImageDraw.Draw(img)
    px_access = img.load()

    def to_px(pt):
        # pixel i phu [i, i+1) -> floor. KHONG kep ve mep: phan nam ngoai khung
        # SVG bi cat bo (giong cairo), khong ve thanh vet doc theo mep anh.
        return (math.floor((pt[0] - x0) * sx), math.floor((pt[1] - y0) * sy))

    for poly in polylines:
        pix = [to_px(p) for p in poly]
        pix = [p for i, p in enumerate(pix) if i == 0 or p != pix[i - 1]]   # bo diem trung lien tiep
        if len(pix) == 1:
            px, py = pix[0]
            if 0 <= px < w_px and 0 <= py < h_px:
                px_access[px, py] = color          # điểm đơn = 1 pixel
        else:
            # nối các điểm cùng subpath -> đường nét 1 pixel
            draw.line(pix, fill=color, width=1)

    os.makedirs(os.path.dirname(png_out) or ".", exist_ok=True)
    img.save(png_out)
    print(f"  -> lưu: {png_out}")
    return {"w_px": w_px, "h_px": h_px, "n_points": n_pts}


if __name__ == "__main__":
    scale_points_to_image(
        "crop_2.svg", "crop_2.png", w_pixels=207, h_pixels=196)
