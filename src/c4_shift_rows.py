import os
import cv2
import numpy as np

OUTPUT_DIR = "output_6"   # luôn lưu kết quả vào đây (không lưu cạnh ảnh gốc)


def shift_odd_rows(image_path, value, output_path=None):
    """Dịch các hàng LẺ (1, 3, 5, ...) theo chiều ngang `value` pixel.

    - value > 0: dịch sang PHẢI, value < 0: dịch sang TRÁI.
    - Pixel tràn ra ngoài biên sẽ xuất hiện lại ở biên bên kia (wrap-around).
    - Các hàng CHẴN (0, 2, 4, ...) giữ nguyên.

    `output_path`: nơi lưu; None = OUTPUT_DIR/<tên ảnh>_c4.png.
    Trả về đường dẫn ảnh đã lưu, hoặc None nếu không đọc được ảnh.
    """
    # IMREAD_UNCHANGED: giữ nguyên kênh alpha / ảnh xám nếu có
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        print(f"{image_path} not found")
        return None

    value = int(value)
    # np.roll theo trục x (axis=1): số dương dịch phải, số âm dịch trái, có wrap
    image[1::2] = np.roll(image[1::2], value, axis=1)
    print(f"Shifted odd rows by {value} px ({'right' if value >= 0 else 'left'})")

    if output_path is None:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(OUTPUT_DIR, f"{stem}_c4.png")
    else:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cv2.imwrite(output_path, image)
    print(f"Saved: {output_path}")
    return output_path


def shift_row_blocks(image_path, value, output_path=None, block=8, n_shift=4):
    """Chia ảnh thành từng khối `block` hàng; trong mỗi khối dịch `n_shift` hàng
    ĐẦU theo chiều ngang `value` pixel, các hàng còn lại giữ nguyên.

    Mặc định block=8, n_shift=4: hàng 1 2 3 4 dịch, 5 6 7 8 giữ nguyên, lặp lại.
    - value > 0: dịch sang PHẢI, value < 0: dịch sang TRÁI (wrap-around).
    - Chiều cao ảnh phải chia hết cho `block`, nếu không -> ValueError.

    `output_path`: nơi lưu; None = OUTPUT_DIR/<tên ảnh>_c4.png.
    Trả về đường dẫn ảnh đã lưu, hoặc None nếu không đọc được ảnh.
    """
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        print(f"{image_path} not found")
        return None

    h = image.shape[0]
    if h % block != 0:
        raise ValueError(f"Image height {h} is not divisible by {block}: {image_path}")

    value = int(value)
    rows = [r for r in range(h) if r % block < n_shift]
    image[rows] = np.roll(image[rows], value, axis=1)
    print(f"Shifted rows 1-{n_shift} of every {block} rows by {value} px "
          f"({'right' if value >= 0 else 'left'})")

    if output_path is None:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(OUTPUT_DIR, f"{stem}_c4.png")
    else:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cv2.imwrite(output_path, image)
    print(f"Saved: {output_path}")
    return output_path


if __name__ == "__main__":
    shift_odd_rows(
        "/home/paihong02/Work/paihong_7/output_6/red_2.png",   # image_path
        -1,                                                    # value
        "/home/paihong02/Work/paihong_7/output_6/red_2_shifted.png",  # output_path
    )
