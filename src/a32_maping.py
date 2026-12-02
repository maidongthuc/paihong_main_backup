import os
import cv2
import numpy as np

THRESHOLD = 0.8
OUTPUT_DIR = "output_6"   # luôn lưu kết quả vào đây (không lưu cạnh ảnh gốc)

TEMPLATE_FILES = {
    "L": "output_2/L.png",
    "R": "output_2/R.png",
    "L_flipped": "output_2/L_flipped.png",
    "R_flipped": "output_2/R_flipped.png",
}


def load_templates():
    templates = {}
    for key, path in TEMPLATE_FILES.items():
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"{path} not found")
        templates[key] = img
    return templates


def _shape(template):
    """Mặt nạ nét chữ của template (1 = nét chữ tối, 0 = nền), dạng float32."""
    s = template.astype(np.int32).sum(axis=2)
    return (s < (s.min() + s.max()) / 2).astype(np.float32)


def match(image, template):
    """Trả về (score, vị trí góc trên-trái) của chữ trong template, KHÔNG phụ thuộc màu.

    So HÌNH DẠNG chữ chứ không so màu: template -> mặt nạ nét chữ; so trên từng kênh
    B, G, R bằng TM_CCOEFF_NORMED (trừ trung bình + chuẩn hoá, nên mọi cặp màu
    nền / chữ đều cho điểm ~1). Lấy |điểm| để nhận cả chữ sáng trên nền tối.
    Kênh nào trong vùng là 1 màu (không có nét) thì bỏ qua, không gây điểm giả.
    """
    shape = _shape(template)
    h, w = shape.shape
    best = None
    for ch in cv2.split(image):
        ch = ch.astype(np.float32)
        res = np.abs(cv2.matchTemplate(ch, shape, cv2.TM_CCOEFF_NORMED))
        # vùng gần như 1 màu trên kênh này -> mẫu số ~0 -> điểm vô nghĩa: bỏ
        mean = cv2.blur(ch, (w, h), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        sq = cv2.blur(ch * ch, (w, h), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        var = (sq - mean * mean)[:res.shape[0], :res.shape[1]]
        res[~np.isfinite(res) | (var < 25.0)] = 0
        best = res if best is None else np.maximum(best, res)
    best = np.clip(best, 0, 1)
    _, max_val, _, max_loc = cv2.minMaxLoc(best)
    return float(max_val), max_loc


def find_label_box(image, x, y, w, h):
    """Tìm khung nhãn (vd "9L") chứa chữ L/R tại (x, y, w, h).

    Khung nhãn = vùng liên thông các pixel có màu giống màu trong template chữ
    (màu nền nhãn + màu chữ). Trả về (x1, y1, x2, y2) hoặc None.
    """
    letter = image[y:y + h, x:x + w]
    colors = np.unique(letter.reshape(-1, 3), axis=0)
    mask = np.zeros(image.shape[:2], np.uint8)
    for c in colors:
        mask |= np.all(image == c, axis=2).astype(np.uint8)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    lab = labels[y + h // 2, x + w // 2]
    if lab == 0:
        return None
    bx, by, bw, bh, _ = stats[lab]
    return bx, by, bx + bw, by + bh


def recolor_letter(template_other, template_side, letter_patch):
    """Tô chữ `template_other` (vd "R") bằng ĐÚNG màu của chữ gốc trong ảnh.

    Template chỉ có 2 màu (nền + chữ) nhưng màu nền có thể khác ảnh thật
    (vd template nền xanh dương, nhãn trong ảnh nền xanh lá). Lấy màu nền / màu chữ
    từ `letter_patch` (chữ gốc, vd "L") tại các pixel nền / chữ của `template_side`.
    """
    def ink(t):          # pixel chữ = màu tối hơn trong template
        return t.astype(int).sum(axis=2) < t.astype(int).sum(axis=2).max() - 60

    def dominant(pixels, fallback):
        if len(pixels) == 0:
            return fallback
        u, c = np.unique(pixels.reshape(-1, 3), axis=0, return_counts=True)
        return u[c.argmax()]

    side_ink = ink(template_side)
    fg = dominant(letter_patch[side_ink], np.array([0, 0, 0], np.uint8))
    bg = dominant(letter_patch[~side_ink], np.array([255, 255, 255], np.uint8))

    out = np.empty_like(template_other)
    other_ink = ink(template_other)
    out[other_ink] = fg
    out[~other_ink] = bg
    return out


def surrounding_color(image, x1, y1, x2, y2):
    """Màu phổ biến nhất trên viền 1 px bao quanh hộp (x1, y1, x2, y2) — dùng để xoá nhãn."""
    H, W = image.shape[:2]
    ring = []
    if y1 - 1 >= 0:
        ring.append(image[y1 - 1, max(x1 - 1, 0):min(x2 + 1, W)])
    if y2 < H:
        ring.append(image[y2, max(x1 - 1, 0):min(x2 + 1, W)])
    if x1 - 1 >= 0:
        ring.append(image[y1:y2, x1 - 1])
    if x2 < W:
        ring.append(image[y1:y2, x2])
    if not ring:
        return np.array([255, 255, 255], np.uint8)
    u, c = np.unique(np.concatenate(ring).reshape(-1, 3), axis=0, return_counts=True)
    return u[c.argmax()]


def swap_green_blue(image):
    """Đổi chỗ màu xanh lá <-> xanh dương (gần đúng, vd (0,230,0), (16,76,210)).

    Xanh lá: G >= 128, R và B <= 80. Xanh dương: B >= 128, R <= 80, G <= 120.
    Đổi bằng cách hoán đổi kênh G và B nên giữ được độ đậm nhạt. Ảnh BGR.
    """
    b = image[..., 0].astype(int)
    g = image[..., 1].astype(int)
    r = image[..., 2].astype(int)
    is_green = (g >= 128) & (r <= 80) & (b <= 80)
    is_blue = (b >= 128) & (r <= 80) & (g <= 120)
    m = is_green | is_blue
    out = image.copy()
    out[m] = image[m][:, [1, 0, 2]]  # BGR -> GBR: hoán đổi kênh B và G
    return out


def process_image(image_path, code_product, side=None):
    """`side`: "L" / "R" để chỉ định bên; None = tự xác định bằng template."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"{image_path} not found")
        return None

    templates = load_templates()

    # 1. Xác định ảnh là L hay R (lấy bên có score cao nhất)
    scores = {s: match(image, templates[s])[0] for s in ("L", "R")}
    if side is None:
        side = max(scores, key=scores.get)
    label_found = scores[side] >= THRESHOLD
    other = "R" if side == "L" else "L"
    if label_found:
        print(f"Side: {side} (score {scores[side]:.2f})")
    else:
        # không có nhãn L/R -> vẫn xử lý, chỉ lật ảnh, không thay chữ L <-> R
        print(f"⚠️ L/R label NOT FOUND (L={scores['L']:.2f}, R={scores['R']:.2f}) "
              f"-> side {side}, flip only")

    # 2. Lật trái-phải chiếc giày. Nhãn size (vd "14L") KHÔNG lật, KHÔNG đổi chỗ:
    #    - xoá nhãn bị lật gương ở vị trí đối xứng (tô màu nền xung quanh)
    #    - dán lại nhãn gốc đúng vị trí cũ, thay chữ L <-> R -> "14R"
    #    - chữ mới tô theo đúng màu nhãn gốc (không lấy màu của file template)
    flipped = cv2.flip(image, 1)
    if label_found:
        W = image.shape[1]
        h, w = templates[side].shape[:2]
        _, (x, y) = match(image, templates[side])
        new_letter = recolor_letter(templates[other], templates[side],
                                    image[y:y + h, x:x + w])
        box = find_label_box(image, x, y, w, h)
        if box is None:
            box = (x, y, x + w, y + h)       # không tách được khung -> chỉ xử lý ô chữ
        x1, y1, x2, y2 = box
        nx1, nx2 = W - x2, W - x1            # vị trí nhãn bị lật gương sau khi flip
        flipped[y1:y2, nx1:nx2] = surrounding_color(flipped, nx1, y1, nx2, y2)
        flipped[y1:y2, x1:x2] = image[y1:y2, x1:x2]   # nhãn gốc, đúng chỗ cũ
        flipped[y:y + h, x:x + w] = new_letter        # L -> R (cùng màu)

    # 3. Lưu ảnh mỗi bên + bản xoay 180 độ có đổi màu (_F) vào OUTPUT_DIR
    out_dir = OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for s, img in ((side, image), (other, flipped)):
        img_f = swap_green_blue(cv2.rotate(img, cv2.ROTATE_180))
        for suffix, out in (("", img), ("_F", img_f)):
            path = os.path.join(out_dir, f"image_{code_product}_{s}{suffix}.png")
            cv2.imwrite(path, out)
            saved.append(path)
            print(f"Saved: {path}")
    return saved


if __name__ == "__main__":
    process_image("aaa.png", "string")
