import xml.etree.ElementTree as ET
import re, math

NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
TOK = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|" + NUM.pattern)


def points(d):
    """Lấy các điểm anchor từ `d`."""
    toks = TOK.findall(d); i = 0; cur = 0j; sub = 0j; pts = []; cmd = None
    def n():
        nonlocal i; v = float(toks[i]); i += 1; return v
    while i < len(toks):
        if toks[i][0].isalpha(): cmd = toks[i]; i += 1
        rel = cmd.islower(); C = cmd.upper()
        if C == "M":
            cur = (cur + complex(n(), n())) if rel else complex(n(), n())
            sub = cur; pts.append(cur); cmd = "l" if rel else "L"
        elif C == "L":
            cur = (cur + complex(n(), n())) if rel else complex(n(), n()); pts.append(cur)
        elif C == "H":
            x = n(); cur = complex(cur.real + x, cur.imag) if rel else complex(x, cur.imag); pts.append(cur)
        elif C == "V":
            y = n(); cur = complex(cur.real, cur.imag + y) if rel else complex(cur.real, y); pts.append(cur)
        elif C in "CSQTA":
            k = {"C": 3, "S": 2, "Q": 2, "T": 1, "A": 1}[C]
            if C == "A": [n() for _ in range(5)]
            for j in range(k):
                p = complex(n(), n()); p = (cur + p) if rel else p
                if j == k - 1: cur = p; pts.append(cur)
        elif C == "Z":
            cur = sub
        else:
            i += 1
    return pts


def mul(A, B):
    a1,b1,c1,d1,e1,f1 = A; a2,b2,c2,d2,e2,f2 = B
    return (a1*a2+c1*b2, b1*a2+d1*b2, a1*c2+c1*d2, b1*c2+d1*d2,
            a1*e2+c1*f2+e1, b1*e2+d1*f2+f1)


def tf(s):
    """transform string -> ma trận."""
    m = (1,0,0,1,0,0)
    if not s: return m
    for name, arg in re.findall(r"(\w+)\s*\(([^)]*)\)", s):
        v = [float(x) for x in NUM.findall(arg)]
        if name == "matrix": t = tuple(v)
        elif name == "translate": t = (1,0,0,1, v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale": t = (v[0],0,0, v[1] if len(v) > 1 else v[0], 0,0)
        else: t = (1,0,0,1,0,0)
        m = mul(m, t)
    return m


def draw_bbox(path_svg, list_index, out_svg, color="red", sw=1.5, pad=10):
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    tree = ET.parse(path_svg); root = tree.getroot()
    par = {c: p for p in root.iter() for c in p}

    def matrix(el):
        m = (1,0,0,1,0,0); chain = []
        while el is not None:
            chain.append(tf(el.get("transform"))); el = par.get(el)
        for t in reversed(chain): m = mul(m, t)
        return m

    # đánh index giống get_svg_paths của main_1: đếm MỌI <path> (kể cả không có d)
    paths = [(e, e.get("d")) for e in root.iter()
             if e.tag.split("}")[-1] == "path"]

    ns = "{http://www.w3.org/2000/svg}"
    for idx in list_index:
        el, d = paths[idx]
        if not d:
            print(f"path[{idx}] không có d -> bỏ qua")
            continue
        m = matrix(el)
        pts = [(m[0]*p.real + m[2]*p.imag + m[4],
                m[1]*p.real + m[3]*p.imag + m[5]) for p in points(d)]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, y0, w, h = min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)
        # nới rộng bbox ra mỗi chiều `pad` đơn vị
        x0 -= pad; y0 -= pad; w += 2*pad; h += 2*pad
        print(f"path[{idx}] x:{x0:.2f} y:{y0:.2f} w:{w:.2f} h:{h:.2f}")
        r = ET.SubElement(root, ns + "rect")
        r.set("x", f"{x0:.3f}"); r.set("y", f"{y0:.3f}")
        r.set("width", f"{w:.3f}"); r.set("height", f"{h:.3f}")
        r.set("fill", "none"); r.set("stroke", color); r.set("stroke-width", str(sw))

    tree.write(out_svg, encoding="utf-8", xml_declaration=True)
    print("Đã ghi:", out_svg)


if __name__ == "__main__":
    draw_bbox("svg/svg_1.svg", [137,147, 229, 248, 340, 321], "bbox_out_2.svg", pad=1)