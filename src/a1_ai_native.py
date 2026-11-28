"""
Convert an Adobe Illustrator file that was saved WITHOUT "Create PDF Compatible File".

Such a file still opens as a PDF, but its only page is a placeholder that says
"This is an Adobe Illustrator File that was saved without PDF Content...".
The real artwork lives in Illustrator's private data (/PieceInfo/Illustrator/Private
/AIPrivateData1..N): a compressed, PostScript-like "AI native" text stream.

This module decompresses that stream and rebuilds the vector art as SVG,
one SVG per artboard.

Supported: paths (m l c v y), fill/stroke colours (CMYK, RGB, gray, spot/custom),
stroke width, fill rule, groups, compound paths, clipping masks, linear/radial
gradients, opacity, hidden layers (skipped), artboards.
Not supported: text, embedded raster images, patterns, live effects / appearance
stacks beyond the basic fill+stroke.
"""
import math
import re
import zlib
from xml.sax.saxutils import escape

import pymupdf

PLACEHOLDER_TEXT = "saved without PDF Content"

# number | (string) | [array] | operator (no digits inside, so "M4274.9" -> "M", "4274.9")
_TOKEN = re.compile(
    r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
    r"|\((?:\\.|[^\\)])*\)"
    r"|\[[^\]]*\]"
    r"|[^\s\d()\[\]+.\-][^\s\d()\[\]]*"
)
_HEX_LINE = re.compile(r"^[0-9A-Fa-f\s]+$")


# --------------------------------------------------------------------------- input

def is_ai_without_pdf_content(doc: pymupdf.Document) -> bool:
    """True if the PDF part is only Illustrator's placeholder page."""
    if len(doc) != 1:
        return False
    if PLACEHOLDER_TEXT not in doc[0].get_text():
        return False
    return _private_data_xrefs(doc) is not None


def _private_data_xrefs(doc):
    for i in range(1, doc.xref_length()):
        obj = doc.xref_object(i) or ""
        if "/AIPrivateData1 " in obj:
            pairs = re.findall(r"/AIPrivateData(\d+) (\d+) 0 R", obj)
            return [x for _, x in sorted((int(n), int(x)) for n, x in pairs)]
    return None


def read_native_data(doc: pymupdf.Document) -> str:
    """Join + decompress the AIPrivateData streams -> AI native text."""
    xrefs = _private_data_xrefs(doc)
    if not xrefs:
        raise ValueError("No Illustrator private data (AIPrivateData) in this file")
    raw = b"".join(doc.xref_stream(x) for x in xrefs)

    zstd_tag = b"%AI24_ZStandard_Data"
    zlib_tag = b"%AI12_CompressedData"
    if raw.startswith(zstd_tag):
        import zstandard  # pip install zstandard
        data = zstandard.ZstdDecompressor().stream_reader(raw[len(zstd_tag):]).read()
    elif raw.startswith(zlib_tag):
        data = zlib.decompressobj().decompress(raw[len(zlib_tag):])
    elif raw.startswith(b"%!PS-Adobe"):
        data = raw
    else:
        raise ValueError(f"Unknown Illustrator private data format: {raw[:30]!r}")
    return data.decode("latin-1")


# --------------------------------------------------------------------------- colours

def _cmyk(c, m, y, k):
    r, g, b = (round(255 * (1 - min(max(v, 0), 1)) * (1 - min(max(k, 0), 1))) for v in (c, m, y))
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgb(r, g, b):
    return "#%02x%02x%02x" % tuple(round(255 * min(max(v, 0), 1)) for v in (r, g, b))


def _gray(v):  # AI "g": 0 = black, 1 = white
    return _rgb(v, v, v)


def _nums(stack):
    return [v for v in stack if isinstance(v, float)]


# --------------------------------------------------------------------------- tree

class _Group:
    def __init__(self, kind, opacity=1.0):
        self.kind = kind          # "layer" | "group" | "clip" | "root"
        self.children = []
        self.clip_id = None
        self.opacity = opacity
        self.visible = True

    def bbox(self):
        boxes = [c.bbox() for c in self.children]
        boxes = [b for b in boxes if b]
        if not boxes:
            return None
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))


class _Path:
    def __init__(self, d, attrs, box):
        self.d, self.attrs, self.box = d, attrs, box

    def bbox(self):
        return self.box


# --------------------------------------------------------------------------- parser

def _parse_gradients(text):
    """%AI5_BeginGradient blocks -> {name: {"type": 0|1, "stops": [(offset, colour, opacity)]}}"""
    grads = {}
    for block in re.findall(r"%AI5_BeginGradient:.*?%AI5_EndGradient", text, re.S):
        m = re.search(r"^(\(.*?\))\s+(\d+)\s+(\d+)\s+Bd\s*$", block, re.M)
        if not m:
            continue
        name, gtype = m.group(1), int(m.group(2))
        stops = []
        for line in block.split("\n"):
            line = line.strip()
            # "%_c m y k 1 opacity 6 mid ramp Bs"   (CMYK)
            # "%_g 0 opacity 6 mid ramp Bs"         (gray)
            if not (line.startswith("%_") and line.endswith(" Bs")):
                continue
            v = [float(t) for t in line[2:-3].split()]
            comps, opacity, ramp = v[:-5], v[-5 + 1], v[-1]
            if len(comps) == 4:
                col = _cmyk(*comps)
            elif len(comps) == 3:
                col = _rgb(*comps)
            else:
                col = _gray(comps[0])
            stops.append((min(max(ramp / 100.0, 0), 1), col, opacity))
        stops.sort()
        if stops:
            grads[name] = {"type": gtype, "stops": stops}
    return grads


def _parse_artboards(text):
    """Artboard list from the document dictionary -> [(name, left, top, right, bottom)] (AI coords, y up)."""
    boards = []
    for m in re.finditer(
            r"%_\((?P<name>(?:\\.|[^\\)])*)\) /UnicodeString \(Name\) ,(?P<body>.*?)(?=%_\((?:\\.|[^\\)])*\) /UnicodeString \(Name\) ,|%_; \(ArtboardArray\)|\Z)",
            text, re.S):
        body = m.group("body")[:4000]
        p1 = re.search(r"%_(\S+) (\S+) /RealPointRelToROrigin\s*%_ \(PositionPoint1\)", body)
        p2 = re.search(r"%_(\S+) (\S+) /RealPointRelToROrigin\s*%_ \(PositionPoint2\)", body)
        if p1 and p2 and "ArtboardUUID" in body:
            x1, y1, x2, y2 = map(float, (*p1.groups(), *p2.groups()))
            boards.append((m.group("name"), min(x1, x2), max(y1, y2), max(x1, x2), min(y1, y2)))
    if not boards:
        cm = re.search(r"%AI3_Cropmarks: (\S+) (\S+) (\S+) (\S+)", text)
        if cm:
            l, b, r, t = map(float, cm.groups())
            boards.append(("Artboard 1", l, t, r, b))
    return boards


class _Parser:
    SKIP_BLOCKS = {
        "%AI5_BeginRaster": "%AI5_EndRaster",
        "%AI14_BeginSymbol": "%AI10_EndSymbol",
        "%AI3_BeginPattern": "%AI3_EndPattern",
        "%AI8_BeginBrushPattern": "%AI8_EndBrushPattern",
        "%AI5_BeginGradient": "%AI5_EndGradient",
    }

    def __init__(self, gradients):
        self.gradients = gradients
        self.defs = []                 # <linearGradient>, <clipPath> ...
        self.root = _Group("root")
        self.stack = [self.root]
        self.fill = "#000000"
        self.stroke = "#000000"
        self.width = 1.0
        self.evenodd = False
        self.pending_opacity = 1.0
        self.saved_fill = None
        self.clip_next = False
        self.d, self.cur, self.box = [], (0.0, 0.0), None
        self.compound = None           # list of subpath strings while inside *u ... *U
        self.compound_attrs = None
        self.compound_box = None
        self.ids = 0

    # -- helpers
    def _id(self, prefix):
        self.ids += 1
        return f"{prefix}{self.ids}"

    def _pt(self, x, y):
        """AI coords (y up) -> SVG coords (y down); returns the pair, tracks the bbox."""
        b = self.box
        self.box = (x, -y, x, -y) if b is None else (min(b[0], x), min(b[1], -y), max(b[2], x), max(b[3], -y))
        return (x, -y)

    def _hidden(self):
        return any(not g.visible for g in self.stack)

    def _gradient(self, name, xo, yo, angle, length, mtx):
        g = self.gradients.get(name)
        if not g:
            return None
        gid = self._id("grad")
        self.defs.append(("grad", gid, g, xo, yo, angle, length, tuple(mtx)))
        return f"url(#{gid})"

    # -- painting
    def _paint(self, op):
        if not self.d:
            return
        if op in "fsbnh":
            self.d.append(("Z", ()))
        d, box = list(self.d), self.box
        self.d, self.box = [], None
        painted = op not in "nN"
        attrs = None
        if painted:
            fill = self.fill if op in "fFbB" else "none"
            stroke = self.stroke if op in "sSbB" else "none"
            attrs = f'fill="{fill}"'
            if fill != "none" and self.evenodd:
                attrs += ' fill-rule="evenodd"'
            if stroke != "none":
                attrs += f' stroke="{stroke}" stroke-width="{self.width:g}"'
            if self.pending_opacity < 1:
                attrs += f' opacity="{self.pending_opacity:g}"'

        if self.compound is not None:
            self.compound.extend(d)
            if attrs and self.compound_attrs is None:
                self.compound_attrs = attrs
            b = self.compound_box
            self.compound_box = box if b is None else (min(b[0], box[0]), min(b[1], box[1]),
                                                       max(b[2], box[2]), max(b[3], box[3]))
            return
        self._emit(d, attrs, box)

    def _emit(self, d, attrs, box):
        if self.clip_next:
            self.clip_next = False
            cid = self._id("clip")
            rule = ' clip-rule="evenodd"' if self.evenodd else ""
            self.defs.append(("clip", cid, d, rule))
            self.stack[-1].clip_id = cid
            return
        if attrs and not self._hidden():
            self.stack[-1].children.append(_Path(d, attrs, box))
            self.pending_opacity = 1.0

    # -- main loop
    def run(self, text):
        skip_until = None
        in_hex = False
        started = False
        for line in text.split("\n"):
            if not started:
                if line.startswith("%AI5_BeginLayer"):
                    started = True
                else:
                    continue
            if skip_until:
                if line.startswith(skip_until):
                    skip_until = None
                continue
            key = line.split(":")[0].rstrip()
            if key in self.SKIP_BLOCKS:
                skip_until = self.SKIP_BLOCKS[key]
                continue
            if line.startswith("%"):
                continue
            if in_hex:
                if ">" in line:
                    in_hex = False
                continue
            # stray hex data (long runs like "BBBCBDBE..."); short lines such as
            # "f", "B", "Bb", "c" are paint/structure operators, not hex.
            stripped = line.strip()
            if len(stripped) >= 16 and _HEX_LINE.match(stripped) and " " not in stripped:
                continue
            self._line(line)
            if line.strip() == "<":
                in_hex = True

    def _line(self, line):
        st = []
        for t in _TOKEN.findall(line):
            if t[0] in "0123456789+-.":
                try:
                    st.append(float(t))
                    continue
                except ValueError:
                    pass
            if t[0] in "([":
                st.append(t)
                continue
            try:
                self._op(t, st)
            except (IndexError, TypeError, ValueError, KeyError):
                pass
            st = []

    def _op(self, t, s):
        n = _nums(s)
        if t == "m":
            self.cur = (n[-2], n[-1]); self.d.append(("M", self._pt(*self.cur)))
        elif t in ("l", "L"):
            self.cur = (n[-2], n[-1]); self.d.append(("L", self._pt(*self.cur)))
        elif t in ("c", "C"):
            a = n[-6:]; self.cur = (a[4], a[5])
            self.d.append(("C", self._pt(a[0], a[1]) + self._pt(a[2], a[3]) + self._pt(a[4], a[5])))
        elif t in ("v", "V"):
            a = n[-4:]; c0 = self.cur; self.cur = (a[2], a[3])
            self.d.append(("C", self._pt(*c0) + self._pt(a[0], a[1]) + self._pt(a[2], a[3])))
        elif t in ("y", "Y"):
            a = n[-4:]; self.cur = (a[2], a[3])
            self.d.append(("C", self._pt(a[0], a[1]) + self._pt(a[2], a[3]) + self._pt(a[2], a[3])))
        elif t in ("f", "F", "s", "S", "b", "B", "n", "N", "h", "H"):
            self._paint(t)
        elif t == "W":
            self.clip_next = True
        # colours
        elif t == "k":
            self.fill = _cmyk(*n[-4:])
        elif t == "K":
            self.stroke = _cmyk(*n[-4:])
        elif t == "g":
            self.fill = _gray(n[-1])
        elif t == "G":
            self.stroke = _gray(n[-1])
        elif t == "Xa":
            self.fill = _rgb(*n[-3:])
        elif t == "XA":
            self.stroke = _rgb(*n[-3:])
        elif t in ("x", "X"):          # c m y k (name) tint type?
            col = _cmyk(*n[:4])
            if t == "x": self.fill = col
            else: self.stroke = col
        elif t in ("Xx", "XX"):        # comps... (name) tint type   type: 0 cmyk, 1 rgb
            typ = n[-1]
            col = _rgb(*n[:3]) if typ == 1 else _cmyk(*n[:4])
            if t == "Xx": self.fill = col
            else: self.stroke = col
        elif t == "w":
            self.width = n[-1]
        elif t == "XR":
            self.evenodd = n[-1] == 1
        elif t == "Xy":                # blendMode opacity isolated knockout ...
            if len(n) >= 2:
                self.pending_opacity = n[1]
        # gradients
        elif t == "Bb":
            self.saved_fill = self.fill
        elif t == "Bg":                # flag (name) xo yo angle length a b c d tx ty 1
            name = next(v for v in s if isinstance(v, str) and v.startswith("("))
            g = n[1:]
            url = self._gradient(name, g[0], g[1], g[2], g[3], g[4:10])
            if url:
                self.fill = url
                self._grad_args = (name, g[0], g[1], g[2], g[3])
        elif t == "Xm" and getattr(self, "_grad_args", None):
            # explicit gradient matrix -> update the gradient created by the preceding Bg
            gid = self.fill[5:-1] if self.fill.startswith("url(#") else None
            for i, item in enumerate(self.defs):
                if item[0] == "grad" and item[1] == gid:
                    self.defs[i] = item[:7] + (tuple(n[-6:]),)
        elif t == "BB":
            if self.saved_fill is not None:
                self.fill = self.saved_fill
            self.saved_fill = None
            self._grad_args = None
        # structure
        elif t in ("u", "q"):
            g = _Group("clip" if t == "q" else "group", self.pending_opacity)
            self.pending_opacity = 1.0
            self.stack[-1].children.append(g); self.stack.append(g)
        elif t in ("U", "Q"):
            if len(self.stack) > 1 and self.stack[-1].kind != "layer":
                self.stack.pop()
        elif t == "*u":
            self.compound, self.compound_attrs, self.compound_box = [], None, None
        elif t == "*U":
            if self.compound:
                self._emit(self.compound, self.compound_attrs, self.compound_box)
            self.compound = None
        elif t == "Lb":                # visible preview enabled printing ...
            g = _Group("layer")
            g.visible = n[0] == 1
            self.stack[-1].children.append(g); self.stack.append(g)
        elif t == "LB":
            while len(self.stack) > 1:
                g = self.stack.pop()
                if g.kind == "layer":
                    break


# --------------------------------------------------------------------------- output

def _fmt_d(d, ox, oy):
    """[(cmd, (x, y, ...))] -> SVG path data, shifted so the artboard's top-left is (0, 0)."""
    out = []
    for cmd, pts in d:
        coords = " ".join(f"{pts[i] - ox:.3f} {pts[i + 1] - oy:.3f}" for i in range(0, len(pts), 2))
        out.append(cmd + coords)
    return " ".join(out)


def _fmt_def(item, ox, oy):
    if item[0] == "clip":
        _, cid, d, rule = item
        return f'<clipPath id="{cid}"><path d="{_fmt_d(d, ox, oy)}"{rule}/></clipPath>'
    _, gid, g, xo, yo, angle, length, (a, b, c, d, tx, ty) = item
    # gradient space -> AI coords (matrix) -> SVG coords (flip y) -> artboard origin
    tr = f'gradientTransform="matrix({a:g} {-b:g} {c:g} {-d:g} {tx - ox:.3f} {-ty - oy:.3f})"'
    stops = "".join(
        f'<stop offset="{o:.4f}" stop-color="{col}"' + (f' stop-opacity="{op:g}"' if op < 1 else "") + "/>"
        for o, col, op in g["stops"])
    if g["type"] == 1:
        return (f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" cx="{xo:g}" cy="{yo:g}" '
                f'r="{abs(length):g}" {tr}>{stops}</radialGradient>')
    rad = math.radians(angle)
    return (f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{xo:g}" y1="{yo:g}" '
            f'x2="{xo + length * math.cos(rad):g}" y2="{yo + length * math.sin(rad):g}" {tr}>'
            f'{stops}</linearGradient>')


def _render(node, box_filter, ox, oy):
    if isinstance(node, _Path):
        return f'<path {node.attrs} d="{_fmt_d(node.d, ox, oy)}"/>'
    if not node.visible:
        return ""
    parts = []
    for c in node.children:
        b = c.bbox()
        if b is None or not box_filter(b):
            continue
        r = _render(c, box_filter, ox, oy)
        if r:
            parts.append(r)
    if not parts:
        return ""
    attrs = ""
    if node.clip_id:
        attrs += f' clip-path="url(#{node.clip_id})"'
    if node.opacity < 1:
        attrs += f' opacity="{node.opacity:g}"'
    if node.kind == "root":
        return "\n".join(parts)
    return f"<g{attrs}>\n" + "\n".join(parts) + "\n</g>"


def native_to_svgs(text):
    """AI native text -> list of (artboard_name, svg_string), one per artboard.

    Each SVG uses viewBox "0 0 w h" (artboard top-left = origin, unit = pt),
    the same convention as PyMuPDF's page.get_svg_image().
    """
    parser = _Parser(_parse_gradients(text))
    parser.run(text)

    boards = _parse_artboards(text)
    if not boards:
        b = parser.root.bbox() or (0, 0, 1, 1)
        boards = [("Artboard 1", b[0], -b[1], b[2], -b[3])]

    result = []
    for name, left, top, right, bottom in boards:
        # artboard box in SVG space (x, -y)
        x0, y0, x1, y1 = left, -top, right, -bottom
        w, h = x1 - x0, y1 - y0

        def inside(b, x0=x0, y0=y0, x1=x1, y1=y1):
            return b[0] < x1 and b[2] > x0 and b[1] < y1 and b[3] > y0

        body = _render(parser.root, inside, x0, y0)
        used = set(re.findall(r'url\(#([^)]+)\)', body))
        defs = [_fmt_def(item, x0, y0) for item in parser.defs if item[1] in used]
        defs = "<defs>\n" + "\n".join(defs) + "\n</defs>\n" if defs else ""
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
               f'version="1.1" width="{w:.3f}" height="{h:.3f}" viewBox="0 0 {w:.3f} {h:.3f}">\n'
               f"<title>{escape(name)}</title>\n{defs}{body}\n</svg>\n")
        result.append((name, svg))
    return result


def ai_native_to_svg(input_path, output_name):
    """Same contract as pdf_to_svg: write <output_name>[_i].svg, return the list of paths."""
    doc = pymupdf.open(input_path)
    try:
        text = read_native_data(doc)
    finally:
        doc.close()
    svgs = native_to_svgs(text)
    multi = len(svgs) > 1
    out = []
    for i, (_, svg) in enumerate(svgs, start=1):
        path = f"{output_name}{f'_{i}' if multi else ''}.svg"
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        out.append(path)
    return out
