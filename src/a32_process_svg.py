import re
import os
import copy
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"


def _get_color(el, attr):
    """Get the color of an element by `attr` ('stroke' or 'fill'),
    looking both at the direct attribute and inside style="..."."""
    # 1) direct attribute
    val = el.get(attr)
    if val:
        return val.strip().lower()
    # 2) inside style
    style = el.get("style")
    if style:
        m = re.search(rf"{attr}\s*:\s*([^;]+)", style)
        if m:
            return m.group(1).strip().lower()
    return None


def get_stroke_colors(svg_path, attr="stroke"):
    """Scan the SVG and return the list of distinct colors used by <path> elements.

    Args:
        svg_path (str): path to the source .svg file.
        attr (str): which color to read, "stroke" (default) or "fill".

    Returns:
        list[str]: distinct colors, sorted, "none"/empty ignored.
    """
    tree = ET.parse(svg_path)
    root = tree.getroot()

    colors = set()
    for el in root.iter():
        if el.tag.split("}")[-1] != "path":
            continue
        color = _get_color(el, attr)
        if color and color != "none":
            colors.add(color)

    return sorted(colors)


def split_svg_by_color(svg_path, colors=None, attr="stroke", output_dir=None):
    """Split one SVG into several files, one per color.
    Each output file keeps only the <path> elements whose color matches.

    Args:
        svg_path (str): path to the source .svg file.
        colors (list[str] | None): colors to split by. If None, detect them
            automatically from the file.
        attr (str): split by "stroke" (default) or "fill".
        output_dir (str): output folder. Defaults to the source file's folder.

    Returns:
        list[str]: paths of the created files.
    """
    if colors is None:
        colors = get_stroke_colors(svg_path, attr=attr)

    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(svg_path))
    os.makedirs(output_dir, exist_ok=True)

    ET.register_namespace("", SVG_NS)

    tree = ET.parse(svg_path)
    root = tree.getroot()

    base = os.path.splitext(os.path.basename(svg_path))[0]
    colors = [c.strip().lower() for c in colors]
    outputs = []

    for color in colors:
        # copy the whole tree (keeps width/height/viewBox/namespace)
        new_root = copy.deepcopy(root)

        # walk and remove the <path> elements that DON'T match the color
        for parent in new_root.iter():
            for child in list(parent):
                if child.tag.split("}")[-1] != "path":
                    continue
                if _get_color(child, attr) != color:
                    parent.remove(child)

        new_tree = ET.ElementTree(new_root)
        safe = color.lstrip("#")
        out_path = os.path.join(output_dir, f"{base}_{safe}.svg")
        new_tree.write(out_path, encoding="utf-8", xml_declaration=True)
        outputs.append(out_path)

    return outputs


def analyze_and_split(svg_path, attr="stroke", output_dir=None):
    """Analyze an SVG: count the distinct stroke colors, then copy the paths
    of each color into its own file (2 colors -> 2 files, and so on).

    Returns:
        (list[str], list[str]): (detected colors, created file paths).
    """
    colors = get_stroke_colors(svg_path, attr=attr)
    print(f"Found {len(colors)} {attr} color(s): {colors}")

    outputs = split_svg_by_color(svg_path, colors, attr=attr, output_dir=output_dir)
    for color, path in zip(colors, outputs):
        print(f"  {color} -> {path}")

    return colors, outputs


if __name__ == "__main__":
    analyze_and_split("svg_1.svg", attr="stroke")
