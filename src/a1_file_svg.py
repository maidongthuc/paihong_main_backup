import os
import pymupdf  # pip install pymupdf
import ezdxf  # pip install ezdxf matplotlib
from ezdxf.addons.drawing import RenderContext, Frontend
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
import matplotlib.pyplot as plt

import io
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

matplotlib.rcParams.update({
    "svg.fonttype": "none",
    "text.usetex": False,
})

import matplotlib.pyplot as plt
import ezdxf
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.math import Matrix44

try:
    from src.a1_ai_native import is_ai_without_pdf_content, ai_native_to_svg
except ImportError:  # chạy trực tiếp trong thư mục src
    from a1_ai_native import is_ai_without_pdf_content, ai_native_to_svg


def get_all_dxf_texts(layout, base_matrix=None) -> list[tuple[str, float, float]]:
    """
    Get all TEXT and MTEXT entities in a DXF, including text inside INSERT/BLOCK.

    Returns:
        list[tuple[str, float, float]]:
            A list of elements in the form (text, x, y).
    """
    if base_matrix is None:
        base_matrix = Matrix44()

    texts = []

    for entity in layout:
        entity_type = entity.dxftype()

        if entity_type == "TEXT":
            position = base_matrix.transform(entity.dxf.insert)
            texts.append((
                entity.dxf.text,
                position.x,
                position.y,
            ))

        elif entity_type == "MTEXT":
            position = base_matrix.transform(entity.dxf.insert)
            texts.append((
                entity.text,
                position.x,
                position.y,
            ))

        elif entity_type == "INSERT":
            block_name = entity.dxf.name

            if layout.doc and layout.doc.blocks:
                block = layout.doc.blocks.get(block_name)

                if block:
                    # Transform the block coordinates into global coordinates
                    new_matrix = entity.matrix44() @ base_matrix

                    texts.extend(
                        get_all_dxf_texts(block, new_matrix)
                    )

    return texts


def convert_dxf(
    file_path: str | os.PathLike,
    svg_path: str | os.PathLike,
    units_per_inch: float = 25.4,
) -> str:
    """
    Convert a DXF file to SVG.

    Args:
        file_path: Path to the input DXF file.
        svg_path: Path to the output SVG file.
        units_per_inch: DXF units per inch.
                       Defaults to 25.4 if DXF uses millimeter units.

    Returns:
        The SVG content as a string.
    """
    file_path = Path(file_path)
    svg_path = Path(svg_path)

    if not file_path.exists():
        raise FileNotFoundError(f"DXF file not found: {file_path}")

    # Read the DXF from a temporary file so ezdxf can auto-detect the encoding
    with tempfile.NamedTemporaryFile(
        suffix=".dxf",
        delete=False,
    ) as temp_file:
        temp_file.write(file_path.read_bytes())
        temp_file_path = temp_file.name

    try:
        doc = ezdxf.readfile(temp_file_path)
    finally:
        os.remove(temp_file_path)

    modelspace = doc.modelspace()

    # Create a matplotlib figure
    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1])

    ax.set_aspect("equal")
    ax.axis("off")

    # Render the DXF geometry
    backend = MatplotlibBackend(ax)
    frontend = Frontend(RenderContext(doc), backend)
    frontend.draw_layout(modelspace, finalize=True)

    # Add hidden text to the SVG so it can still be processed later
    dxf_texts = get_all_dxf_texts(modelspace)

    for text, x, y in dxf_texts:
        if text and text.strip():
            ax.text(
                x,
                y,
                text.strip(),
                color="none",
                alpha=0.0,
            )

    # Automatically determine the actual drawing size
    ax.autoscale(enable=True, tight=True)

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    width = max(xmax - xmin, 1e-9)
    height = max(ymax - ymin, 1e-9)

    fig.set_size_inches(
        width / units_per_inch,
        height / units_per_inch,
    )

    # Create the output directory if it does not already exist
    svg_path.parent.mkdir(parents=True, exist_ok=True)

    # Export SVG to memory
    svg_buffer = io.StringIO()

    fig.savefig(
        svg_buffer,
        format="svg",
        transparent=True,
        bbox_inches="tight",
        pad_inches=0,
    )

    plt.close(fig)

    svg_content = svg_buffer.getvalue()

    # Write the SVG to the file
    svg_path.write_text(svg_content, encoding="utf-8")

    return svg_path

def pdf_to_svg(input_pdf, output_name):
    """Convert a PDF to SVG. Multi-page PDFs save every page."""
    doc = pymupdf.open(input_pdf)
    # .ai saved without "Create PDF Compatible File": the PDF page is only a
    # placeholder text -> rebuild the art from Illustrator's private data instead.
    if is_ai_without_pdf_content(doc):
        doc.close()
        print(f"[convert_to_svg] {input_pdf}: AI file without PDF content -> reading Illustrator native data")
        return ai_native_to_svg(input_pdf, output_name)
    list_svg = []
    multi_page = len(doc) > 1
    for i, page in enumerate(doc, start=1):
        # Suffix the page number only when the PDF has more than one page.
        suffix = f"_{i}" if multi_page else ""
        list_svg.append(f"{output_name}{suffix}.svg")
        with open(f"{output_name}{suffix}.svg", "w", encoding="utf-8") as f:
            f.write(page.get_svg_image())
    doc.close()
    return list_svg





def convert_to_svg(input_path, output_name):
    """Route to the right converter based on the file extension."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".dxf":
        # convert_dxf tra ve 1 Path -> doi thanh list[str] giong pdf_to_svg
        return [str(convert_dxf(input_path, f"{output_name}.svg"))]
    else:
        return pdf_to_svg(input_path, output_name)