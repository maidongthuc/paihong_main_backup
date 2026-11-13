"""Đổi màu pixel bên phải dựa trên pixel bên trái nó.

Quét từng hàng từ trái sang phải. Xét cặp (trái, phải) nằm cạnh nhau:
nếu pixel bên TRÁI là MAU_1 thì đổi màu pixel bên PHẢI theo bảng:

    MAU_1 -> MAU_2            : đổi MAU_2 (bên phải) thành MAU_13
    MAU_1 -> MAU_6            : đổi MAU_6 (bên phải) thành MAU_14
    MAU_1 -> BACKGROUND_SRC   : đổi BACKGROUND_SRC (bên phải) thành MAU_14

Dùng chung định nghĩa màu với change_color.py.
"""

from PIL import Image

def recolor_by_left_neighbor(src_path, dst_path, neighbor_map, wrap=False):
    """Đổi màu pixel bên phải dựa trên pixel bên trái và lưu kết quả.

    Args:
        src_path: đường dẫn ảnh nguồn.
        dst_path: đường dẫn ảnh xuất ra.
        wrap: True -> ảnh lặp vòng theo chiều ngang: pixel bên trái của
            cột 0 là cột cuối cùng (w - 1). False -> cột 0 không được xét.

    Returns:
        Dict đếm số pixel đã đổi cho mỗi cặp (trái, phải).
    """
    im = Image.open(src_path).convert("RGB")
    px = im.load()
    w, h = im.size

    counts = {key: 0 for key in neighbor_map}

    for y in range(h):
        # Đọc màu gốc của cả hàng trước, để việc đổi màu không ảnh hưởng
        # đến việc so sánh của cặp kế tiếp.
        row = [px[x, y] for x in range(w)]
        for x in range(w - 1):
            key = (row[x], row[x + 1])
            if key in neighbor_map:
                px[x + 1, y] = neighbor_map[key]
                counts[key] += 1
        if wrap and w > 1:
            key = (row[w - 1], row[0])
            if key in neighbor_map:
                px[0, y] = neighbor_map[key]
                counts[key] += 1

    im.save(dst_path)
    return counts


def recolor_by_right_neighbor(src_path, dst_path, neighbor_map):
    """Ban doi xung cua recolor_by_left_neighbor: NHIN BEN TRAI.

    Xet cap (pixel dang xet, pixel BEN TRAI no). Neu cap nam trong neighbor_map
    thi doi mau pixel BEN TRAI. Tuc la pixel ben trai duoc doi mau dua tren
    hang xom ben phai cua no. neighbor_map dung cung dang voi
    recolor_by_left_neighbor: {(pixel dang xet, hang xom): mau moi cua hang xom}.

    Returns:
        Dict dem so pixel da doi cho moi cap (dang xet, trai).
    """
    im = Image.open(src_path).convert("RGB")
    px = im.load()
    w, h = im.size

    counts = {key: 0 for key in neighbor_map}

    for y in range(h):
        # Doc mau goc cua ca hang truoc, de viec doi mau khong anh huong
        # den viec so sanh cua cap ke tiep.
        row = [px[x, y] for x in range(w)]
        for x in range(1, w):
            key = (row[x], row[x - 1])
            if key in neighbor_map:
                px[x - 1, y] = neighbor_map[key]
                counts[key] += 1

    im.save(dst_path)
    return counts


if __name__ == "__main__":
    result = recolor_by_left_neighbor("image_recolored.png", "image_neighbor.png", NEIGHBOR_MAP)
    print("saved image_neighbor.png")
