"""Xoá các <path> theo danh sách INDEX cho trước.

Input : - path_svg   : file SVG nguồn
        - indices    : list index path cần XOÁ (vd [3, 12, 45])
Output: - file SVG mới, đã bỏ các path có index trong list.

INDEX được đánh theo THỨ TỰ XUẤT HIỆN của <path> trong file (0,1,2,...)
-> khớp với path_id "_p{idx}" mà a8_extract_feature.py / a21_predict.py sinh ra,
   và giống hệt cách đánh index trong a23_color_paths.py.

path trong <defs> là glyph chữ -> KHÔNG đếm, không xoá (giữ text an toàn).

Cài đặt: chỉ dùng thư viện chuẩn.
"""

import os
import sys
import xml.etree.ElementTree as ET
# from a21_predict import predict_and_process

SVG_NS = "http://www.w3.org/2000/svg"


def register_source_namespaces(svg_in):
    """Giữ prefix namespace gốc; bỏ qua prefix 'ns<số>' mà ET cấm đăng ký."""
    known = {
        "http://www.w3.org/1999/xlink": "xlink",
        "http://www.inkscape.org/namespaces/inkscape": "inkscape",
    }
    for _, (prefix, uri) in ET.iterparse(svg_in, events=["start-ns"]):
        if prefix.startswith("ns") and prefix[2:].isdigit():
            if uri in known:
                ET.register_namespace(known[uri], uri)
            continue
        try:
            ET.register_namespace(prefix, uri)
        except ValueError:
            pass


def delete_paths(svg_in, svg_out, indices):
    """Xoá các path có index trong `indices` khỏi SVG."""
    register_source_namespaces(svg_in)
    tree = ET.parse(svg_in)
    root = tree.getroot()

    # path trong <defs> là glyph chữ -> KHÔNG đếm, không xoá (khớp a23)
    glyph_paths = set()
    for defs in root.iter("{%s}defs" % SVG_NS):
        for p in defs.iter("{%s}path" % SVG_NS):
            glyph_paths.add(id(p))

    want = set(indices)
    idx = 0            # index chạy theo thứ tự path (bỏ qua glyph)
    removed = 0

    # ET không có con trỏ cha -> duyệt từng phần tử cha để xoá con
    # build map con -> cha bằng cách duyệt toàn cây
    parent_of = {}
    for parent in root.iter():
        for child in list(parent):
            parent_of[id(child)] = parent

    # gom các phần tử cần xoá trước (không xoá khi đang đếm để index ổn định)
    to_remove = []
    for el in root.iter("{%s}path" % SVG_NS):
        if not el.get("d"):
            continue
        if id(el) in glyph_paths:
            continue
        if idx in want:
            to_remove.append(el)
        idx += 1

    for el in to_remove:
        parent = parent_of.get(id(el))
        if parent is not None:
            parent.remove(el)
            removed += 1

    missing = sorted(want - set(range(idx)))
    if missing:
        print(f"[canh bao] index vuot so path ({idx}): {missing}")

    ET.register_namespace("", SVG_NS)
    os.makedirs(os.path.dirname(svg_out) or ".", exist_ok=True)
    tree.write(svg_out, encoding="utf-8", xml_declaration=True)
    print(f"{svg_in} -> {svg_out}  (xoa {removed}/{len(want)} path, con lai {idx - removed}/{idx})")


# if __name__ == "__main__":

#     folder = "svg_11"
#     out_dir = "svg_15"
#     os.makedirs(out_dir, exist_ok=True)

#     for root, _, files in os.walk(folder):
#         print(f"Đang xử lý folder: {root} ...")
#         for i, name in enumerate(files):
#             result = predict_and_process(
#                 path_svg=os.path.join(root, name),
#                 model_path="path_selector_dl_line_error_4.pt",
#                 threshold=0.9,
#             )
#             delete_paths(os.path.join(root, name), os.path.join(out_dir, name), result)
