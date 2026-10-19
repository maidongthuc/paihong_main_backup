import os
import cv2
import numpy as np

THRESHOLD = 0.8
OUTPUT_DIR = "output_6"   # luôn lưu kết quả vào đây (không lưu cạnh ảnh gốc)

TEMPLATE_FILES = {
    "1": "output_2/1.png",
    "2": "output_2/2.png",
    "3": "output_2/3.png",
}


def load_templates():
    templates = {}
    for key, path in TEMPLATE_FILES.items():
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"{path} not found")
        templates[key] = img
    return templates


def match_all(image, template, threshold=THRESHOLD):
    """Tìm MỌI vị trí template trong ảnh (score >= threshold).

    Trả về list (score, (x, y)) góc trên-trái. Các match chồng lên nhau chỉ
    giữ 1 cái có score cao nhất.
    """
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    h, w = template.shape[:2]
    ys, xs = np.where(result >= threshold)
    candidates = sorted(zip(result[ys, xs], xs, ys), reverse=True)

    kept = []
    for score, x, y in candidates:
        # bỏ nếu chồng lên 1 match đã giữ (cách nhau chưa tới 1 template)
        if all(abs(x - kx) >= w or abs(y - ky) >= h for _, (kx, ky) in kept):
            kept.append((float(score), (int(x), int(y))))
    return kept


def paste(image, patch, x, y):
    """Dán patch vào image tại góc trên-trái (x, y), cắt phần tràn ra ngoài ảnh."""
    H, W = image.shape[:2]
    h, w = patch.shape[:2]
    x2, y2 = min(x + w, W), min(y + h, H)
    image[y:y2, x:x2] = patch[:y2 - y, :x2 - x]


def replace_number(image_path):
    """Tìm số "1" trong ảnh; nếu có đúng 3 vị trí thì theo thứ tự x:
    nhỏ nhất giữ "1", ở giữa -> "2", lớn nhất -> "3".

    Trả về đường dẫn ảnh đã lưu trong OUTPUT_DIR, hoặc None nếu không đủ 3 vị trí.
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"{image_path} not found")
        return None

    templates = load_templates()

    # 1. Tìm mọi vị trí số "1" trong ảnh
    found = match_all(image, templates["1"])
    print(f"Found {len(found)} position(s) of '1': {[pos for _, pos in found]}")
    if len(found) != 3:
        print(f"❌ Need exactly 3 positions of '1', found {len(found)}")
        return None

    # 2. Sắp xếp theo x rồi thay số: giữa -> "2", lớn nhất -> "3"
    _, (_, mid), (_, last) = sorted(found, key=lambda m: m[1][0])
    paste(image, templates["2"], *mid)
    paste(image, templates["3"], *last)
    print(f"Replaced: '2' at {mid}, '3' at {last}")

    # 3. Lưu vào OUTPUT_DIR
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f"{stem}.png")
    cv2.imwrite(out_path, image)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    replace_number("/home/paihong02/Work/paihong_7/output_6/string_FC.png")
