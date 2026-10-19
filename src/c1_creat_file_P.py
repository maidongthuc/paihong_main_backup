from PIL import Image


def content_height(img):
    b = img.getbbox()          # (left, top, right, bottom)
    return b[3] - b[1]


def row_content_height(sequence):
    return max(content_height(img) for _, img in sequence)


def opaque_by_row(img):
    """{y_nội_bộ: (mép_trái, mép_phải)} của pixel không trong suốt."""
    px = img.load()
    W, H = img.size
    rows = {}
    for yy in range(H):
        xs = [xx for xx in range(W) if px[xx, yy][3] != 0]
        if xs:
            rows[yy] = (min(xs), max(xs))
    return rows


def remove_bg(path_in):
    print(f"remove_bg: {path_in}")
    """Remove RGB nền (theo màu pixel (0,0)) -> lưu *_removed.png, trả về path."""
    path_out = path_in.rsplit(".", 1)[0] + "_removed.png"
    path_out = f"output_6/{path_out.split('/')[-1]}"
    img = Image.open(path_in).convert("RGBA")
    bg_rgb = img.getpixel((0, 0))[:3]
    new_data = [
        (p[0], p[1], p[2], 0) if p[:3] == bg_rgb else p
        for p in img.getdata()
    ]
    img.putdata(new_data)
    img.save(path_out)
    print(f"{path_in}: RGB(0,0)={bg_rgb} -> Đã lưu {path_out}")
    return path_out


def build_P(
    path_P="output_4/P.png",
    path_L="output_4/L.png",
    path_L_F="output_4/L.png",
    path_R="output_4/R.png",
    path_R_F="output_4/R.png",
    wales_per_inch=25.5,
    *,
    BG_COLOR="#91D2E2",
    GAP_X=8,        # khoảng cách NGANG giữa các hình trong 1 hàng
    GAP_Y=8,        # khoảng cách DỌC giữa 2 hàng
    PERIODS=1,      # số chu kỳ theo chiều dọc (HEIGHT = PERIODS * chu_ky)
    divider_path="output_2/duong_phan_hang.png",
    divider_margin_x=34,   # divider bắt đầu / kết thúc cách 2 mép này
    CLEARANCE=8,    # divider cách content < CLEARANCE px (4 chiều) thì bỏ tile
    MIN_RUN=5,      # 1 đoạn divider phải gồm >= MIN_RUN tile liên tiếp mới hiện
):
    """Xếp các motif L/R (xen kẽ) thành ảnh nối liền mạch theo Y, căn giữa ngang,
    dồn khoảng trống thừa xuống đáy, rồi tile đường phân hàng dọc đáy.
    Lưu vào `path_P` và trả về đường dẫn đó."""

    # Cấu hình dẫn xuất
    distance = round(4 * wales_per_inch)
    WIDTH = 1032 - distance
    print(f"WIDTH = {WIDTH}, GAP_X={GAP_X}, GAP_Y={GAP_Y}, PERIODS={PERIODS}")

    # ---- Việc 1: Remove RGB (theo màu pixel (0,0)) ----
    path_L_removed = remove_bg(path_L)
    path_L_F_removed = remove_bg(path_L_F)
    path_R_removed = remove_bg(path_R)
    path_R_F_removed = remove_bg(path_R_F)

    # Nạp ảnh đã remove
    overlay = Image.open(path_L_removed).convert("RGBA")
    overlay_lf = Image.open(path_L_F_removed).convert("RGBA")
    overlay_r = Image.open(path_R_removed).convert("RGBA")
    overlay_rf = Image.open(path_R_F_removed).convert("RGBA")

    # Hai kiểu hàng xen kẽ
    row_L = [(path_L_removed, overlay), (path_L_F_removed, overlay_lf)]
    row_R = [(path_R_removed, overlay_r), (path_R_F_removed, overlay_rf)]
    row_types = [row_L, row_R]   # hàng 1 = L, hàng 2 = R, hàng 3 = L, ...

    # ---- Việc 2: Tính chu kỳ dọc và chiều cao canvas để NỐI LIỀN MẠCH theo Y ----
    # 1 chu kỳ = 1 hàng L + 1 hàng R, mỗi hàng chiếm (content_h + GAP_Y) theo chiều dọc.
    hL = row_content_height(row_L)
    hR = row_content_height(row_R)
    period = (hL + GAP_Y) + (hR + GAP_Y)
    HEIGHT = period * PERIODS
    print(f"content_h L={hL}, R={hR} -> chu kỳ dọc = {period}, HEIGHT = {HEIGHT}")

    # ---- Việc 3: Tạo lớp nội dung trong suốt (sẽ căn giữa rồi dán lên nền sau) ----
    base = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    print(f"Đã tạo lớp nội dung ({WIDTH}x{HEIGHT})")

    def place_next(img, right_profile, baseline, gap_x=8):
        """Đặt img sao cho ĐÁY nội dung tại `baseline`, đẩy sát trái để cách nội dung
        đã có trong hàng `gap_x` px. Trả về (x, y, top_glob) hoặc None nếu hết chỗ ngang."""
        bbox = img.getbbox()
        y = baseline - bbox[3]
        rows = opaque_by_row(img)

        if not right_profile:
            x = 0 - bbox[0]
        else:
            left_glob = {y + yy: l for yy, (l, r) in rows.items()}
            common = [gy for gy in left_glob if gy in right_profile]
            if common:
                x = max(right_profile[gy] + 1 + gap_x - left_glob[gy] for gy in common)
            else:
                x = 0 - bbox[0]

        if x + bbox[2] > base.width:
            return None

        base.alpha_composite(img, (x, y))
        for yy, (l, r) in rows.items():
            gy = y + yy
            gx = x + r
            if gy not in right_profile or gx > right_profile[gy]:
                right_profile[gy] = gx
        return (x, y, y + bbox[1])

    def fill_row(sequence, baseline, gap_x=8):
        """Xếp xen kẽ ảnh thành 1 hàng, đáy nội dung tại `baseline`.
        Trả về Y toàn cục của đỉnh nội dung cao nhất trong hàng."""
        right_profile = {}
        top_min = baseline
        i = 0
        while True:
            name, img = sequence[i % len(sequence)]
            res = place_next(img, right_profile, baseline, gap_x)
            if res is None:
                break
            x, y, top_glob = res
            top_min = min(top_min, top_glob)
            print(f"  [{i}] {name} tại ({x}, {y})")
            i += 1
        return top_min

    # ---- Việc 4: Xếp các hàng từ dưới lên, lấp đúng HEIGHT (bội số chu kỳ) ----
    baseline = HEIGHT
    r = 0
    while True:
        seq = row_types[r % 2]
        if baseline - row_content_height(seq) < 0:
            break
        print(f"Hàng {r + 1} ({'L/L_F' if r % 2 == 0 else 'R/R_F'}):")
        row_top = fill_row(seq, baseline=baseline, gap_x=GAP_X)
        baseline = row_top - GAP_Y
        r += 1

    # ---- Việc 5: Căn giữa nội dung theo chiều ngang + dồn khoảng trống thừa xuống đáy ----
    # base hiện chỉ chứa nội dung (nền trong suốt) đã xếp sát trái.
    cbbox = base.getbbox()  # (left, top, right, bottom) vùng nội dung thật
    content_w = cbbox[2] - cbbox[0]
    free_x = WIDTH - content_w        # tổng khoảng trống ngang còn lại
    shift = free_x // 2 - cbbox[0]    # chia đôi + bù mép trái hiện tại
    print(f"Nội dung rộng {content_w}px, khoảng trống ngang {free_x}px -> dịch {shift}px để căn giữa")

    # Dồn khoảng trống dọc thừa xuống ĐÁY: đẩy nội dung lên top (top-align theo Y).
    # cbbox[1] = mép trên nội dung hiện tại; dịch lên -cbbox[1] để content bắt đầu tại y=0.
    shift_y = -cbbox[1]
    free_y = HEIGHT - (cbbox[3] - cbbox[1])   # khoảng trống dọc dồn xuống đáy
    print(f"Nội dung cao {cbbox[3] - cbbox[1]}px, dịch dọc {shift_y}px -> dồn {free_y}px khoảng trống xuống đáy")

    # ---- Việc 6: Mở rộng thêm mỗi bên distance/2 (distance lẻ -> mỗi bên +1) ----
    pad_each = (distance + 1) // 2 if distance % 2 else distance // 2
    FINAL_WIDTH = WIDTH + 2 * pad_each
    print(f"distance={distance} -> pad mỗi bên {pad_each}px, WIDTH: {WIDTH} -> {FINAL_WIDTH}")

    # Tạo canvas nền cuối và dán nội dung đã căn giữa + đẩy thêm pad_each sang phải
    canvas = Image.new("RGBA", (FINAL_WIDTH, HEIGHT), BG_COLOR)
    canvas.alpha_composite(base, (shift + pad_each, shift_y))

    # ---- Việc 7: Tile "duong_phan_hang" dọc theo đáy canvas ----
    #   X bắt đầu tại divider_margin_x, tile ngang tới X = FINAL_WIDTH - divider_margin_x.
    #   Y = HEIGHT - h  -> divider nằm sát mép đáy.
    #   step = w - 1  -> lùi về 1 ô, overlap 1px, không chừa khoảng hở (vd 1->1, 2->3, 3->5...).
    divider = Image.open(divider_path).convert("RGBA")
    dw, dh = divider.size
    x_start = divider_margin_x
    x_end = FINAL_WIDTH - divider_margin_x
    y_div = HEIGHT - dh
    step = max(1, dw - 1)

    # Offset để quy đổi toạ độ canvas -> base (lớp nội dung, nền trong suốt).
    content_off_x = shift + pad_each
    content_off_y = shift_y

    def divider_too_close(cx, cy, w, h, margin=CLEARANCE):
        """True nếu có pixel content nằm trong vùng tile mở rộng `margin`px (4 chiều)."""
        # Vùng tile mở rộng theo 4 chiều, chuyển sang toạ độ base.
        bx0 = (cx - margin) - content_off_x
        by0 = (cy - margin) - content_off_y
        bx1 = (cx + w + margin) - content_off_x
        by1 = (cy + h + margin) - content_off_y
        # Cắt về trong biên của base.
        bx0 = max(0, bx0); by0 = max(0, by0)
        bx1 = min(base.width, bx1); by1 = min(base.height, by1)
        if bx0 >= bx1 or by0 >= by1:
            return False   # vùng nằm ngoài lớp nội dung -> chắc chắn không có content
        return base.crop((bx0, by0, bx1, by1)).getbbox() is not None

    # 1) Liệt kê các vị trí tile và xác định vị trí nào đủ khoảng cách để vẽ.
    positions = list(range(x_start, x_end + 1, step))
    drawable = [not divider_too_close(px, y_div, dw, dh) for px in positions]

    # 2) Gom thành các đoạn liên tiếp; chỉ giữ đoạn có >= MIN_RUN tile.
    final_draw = [False] * len(positions)
    i = 0
    while i < len(positions):
        if not drawable[i]:
            i += 1
            continue
        j = i
        while j < len(positions) and drawable[j]:
            j += 1
        if (j - i) >= MIN_RUN:
            for k in range(i, j):
                final_draw[k] = True
        i = j

    # 3) Vẽ các tile được giữ lại.
    n_div = 0
    for px, do_draw in zip(positions, final_draw):
        if do_draw:
            canvas.alpha_composite(divider, (px, y_div))
            n_div += 1
    print(f"Đã tile divider {n_div}/{len(positions)} tile "
          f"(clearance>={CLEARANCE}px, đoạn>={MIN_RUN}), X {x_start}->{x_end}, "
          f"step={step}, Y={y_div} (h={dh})")

    canvas.save(path_P)
    print(f"Đã lưu {path_P}. Nối liền mạch theo Y (chu kỳ {period}px), nội dung căn giữa ngang.")
    return path_P


if __name__ == "__main__":
    build_P(
        path_P="output_4/P.png",
        path_L="output_4/L.png",
        path_L_F="output_4/L.png",
        path_R="output_4/R.png",
        path_R_F="output_4/R.png",
        wales_per_inch=25.5,
    )
