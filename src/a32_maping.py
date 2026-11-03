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


def match(image, template):
    """Trả về (score, vị trí góc trên-trái) của template trong ảnh."""
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    return max_val, max_loc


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

    # 2. Lật trái-phải. Nhãn (vd "9L") cũng bị lật gương, nên dán lại khung
    #    nhãn gốc (chưa lật) vào vị trí đối xứng rồi thay chữ L <-> R -> "9R"
    flipped = cv2.flip(image, 1)
    if label_found:
        W = image.shape[1]
        h, w = templates[side].shape[:2]
        _, (x, y) = match(image, templates[side])
        box = find_label_box(image, x, y, w, h)
        if box is not None:
            x1, y1, x2, y2 = box
            nx1 = W - x2  # vị trí khung nhãn sau khi lật
            flipped[y1:y2, nx1:nx1 + (x2 - x1)] = image[y1:y2, x1:x2]
            lx = nx1 + (x - x1)  # chữ L/R giữ nguyên vị trí trong khung
            flipped[y:y + h, lx:lx + w] = templates[other]
        else:
            # fallback: chỉ thay chữ L/R đã lật
            score, (x, y) = match(flipped, templates[f"{side}_flipped"])
            if score >= THRESHOLD:
                flipped[y:y + h, x:x + w] = templates[other]
            else:
                print(f"❌ {side}_flipped NOT FOUND (score {score:.2f})")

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
