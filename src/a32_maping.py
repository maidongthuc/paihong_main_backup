import os
import cv2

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


def process_image(image_path, code_product):
    image = cv2.imread(image_path)
    if image is None:
        print(f"{image_path} not found")
        return None

    templates = load_templates()

    # 1. Xác định ảnh là L hay R (lấy bên có score cao nhất)
    scores = {s: match(image, templates[s])[0] for s in ("L", "R")}
    side = max(scores, key=scores.get)
    if scores[side] < THRESHOLD:
        print(f"❌ L/R NOT FOUND (L={scores['L']:.2f}, R={scores['R']:.2f})")
        return None
    other = "R" if side == "L" else "L"
    print(f"Side found: {side} (score {scores[side]:.2f})")

    # 2. Lật trái-phải, tìm nhãn đã lật rồi dán nhãn bên kia đúng vị trí
    flipped = cv2.flip(image, 1)
    score, (x, y) = match(flipped, templates[f"{side}_flipped"])
    if score >= THRESHOLD:
        h, w = templates[other].shape[:2]
        flipped[y:y + h, x:x + w] = templates[other]
    else:
        print(f"❌ {side}_flipped NOT FOUND (score {score:.2f})")

    # 3. Lưu ảnh mỗi bên + bản xoay 180 độ (_F) vào OUTPUT_DIR
    out_dir = OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for s, img in ((side, image), (other, flipped)):
        for suffix, out in (("", img), ("_F", cv2.rotate(img, cv2.ROTATE_180))):
            path = os.path.join(out_dir, f"image_{code_product}_{s}{suffix}.png")
            cv2.imwrite(path, out)
            saved.append(path)
            print(f"Saved: {path}")
    return saved


if __name__ == "__main__":
    process_image("aaa.png", "string")
