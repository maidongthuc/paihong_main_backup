from PIL import Image, ImageChops


def merge_images(image_paths, output_path="merged.png", background="white"):
    """
    Merge nhiều ảnh (mỗi ảnh 1 line màu) thành 1 ảnh, xep chong theo LAYER.

    image_paths[0] nam DUOI CUNG, image_paths[-1] nam TREN CUNG. Anh sau de
    len anh truoc: neu mot pixel la giao diem cua 2 anh tro len (nhieu anh cung
    co pixel khong-phai-nen tai vi tri do), thi lay mau cua anh nam tren cung
    (anh co index lon nhat). Pixel nen cua anh tren khong che anh duoi.

    Tham số:
        image_paths (list[str]): danh sách đường dẫn các ảnh cần merge,
            theo thu tu tu duoi len tren.
        output_path (str): nơi lưu ảnh kết quả.
        background (str): "white" hoặc "black" (mau nen).

    Trả về:
        str: đường dẫn ảnh đã lưu.
    """
    if not image_paths:
        raise ValueError("image_paths rỗng.")

    if background not in ("white", "black"):
        raise ValueError('background phải là "white" hoặc "black".')

    bg = (255, 255, 255) if background == "white" else (0, 0, 0)

    # dùng RGB để so màu ổn định (bỏ alpha)
    imgs = [Image.open(p).convert("RGB") for p in image_paths]

    w = max(im.width for im in imgs)
    h = max(im.height for im in imgs)

    merged = Image.new("RGB", (w, h), bg)
    bg_layer = Image.new("RGB", (w, h), bg)

    # Ve lan luot tu duoi len: image_paths[0] truoc, image_paths[-1] sau cung,
    # nen anh sau de len (che) anh truoc tai cac pixel giao nhau.
    for im in imgs:
        # Dat anh len layer full-size (phan thieu la nen).
        layer = Image.new("RGB", (w, h), bg)
        layer.paste(im, (0, 0))

        # non_bg: pixel khac mau nen (thuoc line/vung mau cua anh nay).
        diff = ImageChops.difference(layer, bg_layer).convert("L")
        non_bg = diff.point(lambda v: 255 if v > 0 else 0)

        # Chi to pixel khac nen -> phan nen cua anh tren khong xoa anh duoi.
        merged.paste(layer, (0, 0), non_bg)

    merged.save(output_path)
    return output_path


if __name__ == "__main__":
    out = merge_images(
        ["output_6/2.png", "output_6/svg_4_0000ff.png"],
        "merged.png",
        background="white",   # đổi thành "black" nếu nền đen
    )
    print("Saved:", out)