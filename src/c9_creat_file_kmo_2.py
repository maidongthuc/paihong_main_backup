"""Create a jacquard XML file (like FC/msr_jac.xml) from an image.

Structure produced (matches msr_jac.xml):

    <PROCADJACQUARDMUSTER ...>
      <BREITENAUFBAU AnzahlTeilRapporte="1" Formel="a">
        <TEILRAPPORT breite="W"/>
      </BREITENAUFBAU>
      <LAENGENAUFBAU AnzahlTeilRapporte="1" Formel="a">
        <TEILRAPPORT laenge="H"/>
      </LAENGENAUFBAU>
      <JACQUARDMATRIZEN anzahlMatrizen="1">
        <JACQUARDMASCHINENMATRIX breite="W" laenge="H" zeilenlaenge="W/8"
            anzahlBarren="1" RT="1" anzahlGrundnadeln="1"
            encoding="BASE64" data="<base64 bit matrix>"/>
      </JACQUARDMATRIZEN>
    </PROCADJACQUARDMUSTER>

The bit matrix is packed row-major, one bit per pixel (1 = white / set),
each row padded to a whole number of bytes -- the same layout test_4.py decodes.
"""

import base64
from pathlib import Path

import numpy as np
from PIL import Image



def encode_matrix(image_path, threshold=127, invert=False):
    """Return (base64_str, width, height, zeilenlaenge_bytes) for the image."""
    img = Image.open(image_path).convert("L")
    print(image_path)
    w, h = img.size
    bits = (np.asarray(img) > threshold).astype(np.uint8)  # 1 = white
    if invert:
        bits = 1 - bits

    # Pack each row independently so every row starts on a byte boundary.
    packed = np.packbits(bits, axis=1)           # shape (h, ceil(w/8))
    zeilenlaenge = packed.shape[1]
    b64 = base64.b64encode(packed.tobytes()).decode("ascii")
    return b64, w, h, zeilenlaenge


def create_jacquard_xml(
    image_path,
    output_path,
    muster_name="FC",
    maschinen_name="RSJ_5_1",
    muster_datum="06.07.2026",
    feinheit="24",
    provider="FinePro",
    provided_on=" 6.07.2026",
    provider_software="FinePro Data",
    mc_breite_zoll="130",
    rt="1",
    threshold=127,
    invert=False,
):
    """Build a jacquard XML file from an image and save it to output_path."""
    b64, w, h, zeilenlaenge = encode_matrix(image_path, threshold, invert)

    xml = (
        f'<PROCADJACQUARDMUSTER formatVersion="1.3" musterName="{muster_name}" '
        f'maschinenName="{maschinen_name}" musterDatum="{muster_datum}" '
        f'feinheit="{feinheit}" Provider="{provider}" Provided_on="{provided_on}" '
        f'ProviderSoftware="{provider_software}" mc_breite_zoll="{mc_breite_zoll}">'
        f'<BREITENAUFBAU AnzahlTeilRapporte="1" Formel="a">'
        f'<TEILRAPPORT breite="{w}"/></BREITENAUFBAU>'
        f'<LAENGENAUFBAU AnzahlTeilRapporte="1" Formel="a">'
        f'<TEILRAPPORT laenge="{h}"/></LAENGENAUFBAU>'
        f'<JACQUARDMATRIZEN anzahlMatrizen="1">'
        f'<JACQUARDMASCHINENMATRIX breite="{w}" laenge="{h}" '
        f'zeilenlaenge="{zeilenlaenge}" anzahlBarren="1" RT="{rt}" '
        f'anzahlGrundnadeln="1" encoding="BASE64" data="{b64}"/>'
        f'</JACQUARDMATRIZEN></PROCADJACQUARDMUSTER>'
    )

    Path(output_path).write_text(xml, encoding="utf-8")
    print(f"Image: {image_path} ({w}x{h}), zeilenlaenge={zeilenlaenge} bytes")
    print(f"base64 length: {len(b64)}")
    print(f"Saved XML: {output_path}")
    return output_path
