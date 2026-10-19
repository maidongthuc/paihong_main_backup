"""Create a PROCADMUSTER XML file (the "EL" pattern header, no image matrix).

Structure produced:

    <PROCADMUSTER formatVersion="1.3" musterName="JC" maschinenName="RSJ_5_1"
        musterDatum="10.09.2026" musterLaenge="1168" feinheit="24"
        Provider=" / EAT-CM3-7803466" Provided_on="10.09.2026"
        ProviderSoftware="EAT DesignScope Raschel  2024.24.64.91"
        mc_breite_zoll="130" Memo="">
      <BREITENAUFBAU AnzahlTeilRapporte="1" Formel="a" Hauptrapport="-1">
        <TEILRAPPORT breite="3120"/>
      </BREITENAUFBAU>
      <BARREN barrenzahl="0"/>
    </PROCADMUSTER>

Unlike c9_creat_file_kmo_2.py this header carries no image/base64 matrix,
only the machine + pattern parameters.
"""

from pathlib import Path


def create_el_xml(
    output_path,
    breite=3120,
    muster_laenge=1168,
    muster_name="JC",
    maschinen_name="RSJ_5_1",
    muster_datum="10.09.2026",
    feinheit="24",
    provider="Finepro",
    provided_on="10.09.2026",
    provider_software="Finepro",
    mc_breite_zoll="130",
    memo="",
    barrenzahl=0,
):
    """Build a PROCADMUSTER XML file and save it to output_path.

    Args:
        output_path (str): where to save the .xml file.
        breite (int): width of the TEILRAPPORT.
        muster_laenge (int): pattern length (musterLaenge).
        ... the rest mirror the PROCADMUSTER attributes.

    Returns:
        str: the saved XML path.
    """
    xml = (
        f'<PROCADMUSTER formatVersion="1.3" musterName="{muster_name}" '
        f'maschinenName="{maschinen_name}" musterDatum="{muster_datum}" '
        f'musterLaenge="{muster_laenge}" feinheit="{feinheit}" '
        f'Provider="{provider}" Provided_on="{provided_on}" '
        f'ProviderSoftware="{provider_software}" mc_breite_zoll="{mc_breite_zoll}" '
        f'Memo="{memo}">'
        f'<BREITENAUFBAU AnzahlTeilRapporte="1" Formel="a" Hauptrapport="-1">'
        f'<TEILRAPPORT breite="{breite}"/></BREITENAUFBAU>'
        f'<BARREN barrenzahl="{barrenzahl}"/>'
        f'</PROCADMUSTER>'
    )

    Path(output_path).write_text(xml, encoding="utf-8")
    print(f"Saved XML: {output_path}  (breite={breite}, musterLaenge={muster_laenge})")
    return output_path


if __name__ == "__main__":
    create_el_xml("msr_el.xml", breite=3120, muster_laenge=1168, muster_name="JC", maschinen_name="RSJ_5_1",
                  muster_datum="10.09.2026", provided_on="10.09.2026")
