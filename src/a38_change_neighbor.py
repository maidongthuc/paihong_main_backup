"""Đổi màu pixel dựa trên các pixel lân cận theo 4 phía (trên/dưới/trái/phải).

Quét từng pixel. Với mỗi pixel, xét 4 pixel lân cận. Nếu cặp
(màu lân cận, màu pixel hiện tại) có trong bảng `neighbor_map` thì đổi
màu pixel hiện tại thành giá trị tương ứng, ví dụ:

    (MAU_1, MAU_2)          -> đổi MAU_2 thành MAU_13
    (MAU_1, MAU_6)          -> đổi MAU_6 thành MAU_14
    (MAU_1, BACKGROUND_SRC) -> đổi BACKGROUND_SRC thành MAU_14

Dùng chung định nghĩa màu với change_color.py.
"""

from PIL import Image

# 4 hướng: trái, phải, trên, dưới
_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def recolor_by_neighbor(src_path, dst_path, neighbor_map):
    """Đổi màu pixel dựa trên các pixel lân cận theo 4 phía và lưu kết quả.

    Args:
        src_path: đường dẫn ảnh nguồn.
        dst_path: đường dẫn ảnh xuất ra.
        neighbor_map: dict {(màu_lân_cận, màu_hiện_tại): màu_mới}.

    Returns:
        Dict đếm số pixel đã đổi cho mỗi cặp (lân cận, hiện tại).
    """
    im = Image.open(src_path).convert("RGB")
    px = im.load()
    w, h = im.size

    # Đọc toàn bộ màu gốc trước, để việc đổi màu không ảnh hưởng
    # đến việc so sánh của các pixel kế tiếp (so trên ảnh gốc).
    src = [[px[x, y] for x in range(w)] for y in range(h)]

    counts = {key: 0 for key in neighbor_map}

    for y in range(h):
        for x in range(w):
            cur = src[y][x]
            # Xét 4 pixel lân cận; đổi màu nếu khớp cặp trong map.
            for dx, dy in _NEIGHBORS:
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx >= w or ny >= h:
                    continue
                key = (src[ny][nx], cur)
                if key in neighbor_map:
                    px[x, y] = neighbor_map[key]
                    counts[key] += 1
                    break  # đã đổi -> không xét tiếp các hướng còn lại

    im.save(dst_path)
    return counts


if __name__ == "__main__":
    result = recolor_by_neighbor("image_recolored.png", "image_neighbor.png", NEIGHBOR_MAP)
    print("saved image_neighbor.png")
