"""Create a PROCADMUSTER "EL" XML with BARREN / BARRE / KETTE chains.

Structure produced:

    <PROCADMUSTER formatVersion="1.3" musterName="" maschinenName="RSJ_5_1_EL"
        musterDatum="15.09.2026" musterLaenge="600" feinheit="24" ...>
      <BREITENAUFBAU AnzahlTeilRapporte="1" Formel="a" Hauptrapport="-1">
        <TEILRAPPORT breite="3312"/>
      </BREITENAUFBAU>
      <BARREN barrenzahl="6">
        <BARRE barrentyp="1" barreAktiv="1">
          <KETTE ... laenge="600">
            <KG UL="0" UeL="0"/>       (laenge times)
            ...
          </KETTE>
          <FADENFUEHRERLISTE anzahlFadenfuehrer="0"/>
        </BARRE>
        ...                            (barrenzahl times)
      </BARREN>
    </PROCADMUSTER>

Unlike c9_create_el_xml.py this header carries several BARRE chains, each with
`laenge` repeated <KG UL=".." UeL=".."/> rows.
"""

from pathlib import Path


def create_el_xml_2(
    output_path,
    barrenzahl=6,
    laenge=600,
    kg_pattern=None,
    barrentyp=1,
    barre_aktiv=1,
    breite=3312,
    muster_name="",
    maschinen_name="RSJ_5_1_EL",
    muster_datum="15.09.2026",
    muster_laenge=600,
    feinheit="24",
    provider="FinePro",
    provided_on="15.09.2026",
    provider_software="FinePro Data",
    mc_breite_zoll="130",
    memo="",
    # KETTE limits (giu nguyen mac dinh theo mau)
    zul_max_kg=3,
    zul_min_kg=0,
    max_versatzsprung=3,
    min_versatzsprung=0,
    max_ueberlegungssprung=1,
    min_ueberlegungssprung=0,
):
    """Build a PROCADMUSTER XML with `barrenzahl` BARRE chains and save it.

    Cac tham so theo tung BARRE (barrentyp, zul_max_kg, zul_min_kg,
    max_versatzsprung, min_versatzsprung, max_ueberlegungssprung,
    min_ueberlegungssprung) nhan CA hai dang:
      - 1 so   -> dung chung cho moi BARRE.
      - 1 mang -> moi BARRE lay gia tri tuong ung theo index (do dai = barrenzahl).

    kg_pattern: mang 3 chieu (barrenzahl x n x 2) - moi BARRE 1 danh sach cap
        [UL, UeL]. Pattern nay se LAP LAI cho den khi du `laenge` dong <KG>.
        Vd 1 BARRE co pattern [[1,2],[3,4],[5,6]] va laenge=600 ->
        UL/UeL lan luot 1/2, 3/4, 5/6, 1/2, 3/4, 5/6, ... (200 lan) = 600 dong.
        Neu None -> tat ca cac dong <KG> deu la UL="0" UeL="0".

    Args:
        output_path (str): where to save the .xml file.
        barrenzahl (int): so BARRE (vd 6 hay 8).
        laenge (int): so dong <KG> trong moi KETTE (vd 600) - cung la laenge cua KETTE.
        kg_pattern (list | None): mang barrenzahl x n x 2 cac cap [UL, UeL] cho moi BARRE.
        barrentyp (int | list): gia tri barrentyp cho moi <BARRE>.
        barre_aktiv (int | list): gia tri barreAktiv cho moi <BARRE> (1 = bat, 0 = tat).
        breite (int): breite cua TEILRAPPORT.
        ... phan con lai la cac attribute cua PROCADMUSTER.

    Returns:
        str: the saved XML path.
    """
    def per_barre(value, name):
        """Chuan hoa 1 tham so ve list do dai barrenzahl (so -> lap lai)."""
        if isinstance(value, (list, tuple)):
            if len(value) != barrenzahl:
                raise ValueError(
                    f"{name}: can {barrenzahl} phan tu (barrenzahl), nhung nhan {len(value)}"
                )
            return list(value)
        return [value] * barrenzahl

    typ_list = per_barre(barrentyp, "barrentyp")
    aktiv_list = per_barre(barre_aktiv, "barre_aktiv")
    zmax_list = per_barre(zul_max_kg, "zul_max_kg")
    zmin_list = per_barre(zul_min_kg, "zul_min_kg")
    vmax_list = per_barre(max_versatzsprung, "max_versatzsprung")
    vmin_list = per_barre(min_versatzsprung, "min_versatzsprung")
    umax_list = per_barre(max_ueberlegungssprung, "max_ueberlegungssprung")
    umin_list = per_barre(min_ueberlegungssprung, "min_ueberlegungssprung")

    def build_kg_rows(pairs):
        """Tao chuoi <KG> dai `laenge` bang cach LAP LAI danh sach cap [UL, UeL]."""
        if not pairs:  # khong co pattern -> mac dinh UL="0" UeL="0" cho moi dong
            return '<KG UL="0" UeL="0"/>' * laenge
        rows = []
        for k in range(laenge):
            p = pairs[k % len(pairs)]  # lap lai pattern
            rows.append(f'<KG UL="{p[0]}" UeL="{p[1]}"/>')
        return "".join(rows)

    # kg_pattern: None -> moi BARRE khong co pattern rieng.
    if kg_pattern is None:
        patterns = [None] * barrenzahl
    else:
        if len(kg_pattern) != barrenzahl:
            raise ValueError(
                f"kg_pattern: can {barrenzahl} phan tu (barrenzahl), nhung nhan {len(kg_pattern)}"
            )
        patterns = kg_pattern

    # Dung tung BARRE theo gia tri rieng cua no.
    barres = []
    for i in range(barrenzahl):
        kg_rows = build_kg_rows(patterns[i])
        kette = (
            f'<KETTE zulMaxKG="{zmax_list[i]}" zulMinKG="{zmin_list[i]}" '
            f'maxVersatzsprung="{vmax_list[i]}" minVersatzsprung="{vmin_list[i]}" '
            f'maxUeberlegungssprung="{umax_list[i]}" '
            f'minUeberlegungssprung="{umin_list[i]}" laenge="{laenge}">'
            f'{kg_rows}'
            f'</KETTE>'
        )
        barres.append(
            f'<BARRE barrentyp="{typ_list[i]}" barreAktiv="{aktiv_list[i]}">'
            f'{kette}'
            f'<FADENFUEHRERLISTE anzahlFadenfuehrer="0"/>'
            f'</BARRE>'
        )

    barren = f'<BARREN barrenzahl="{barrenzahl}">' + "".join(barres) + '</BARREN>'

    xml = (
        f'<PROCADMUSTER formatVersion="1.3" musterName="{muster_name}" '
        f'maschinenName="{maschinen_name}" musterDatum="{muster_datum}" '
        f'musterLaenge="{muster_laenge}" feinheit="{feinheit}" '
        f'Provider="{provider}" Provided_on="{provided_on}" '
        f'ProviderSoftware="{provider_software}" mc_breite_zoll="{mc_breite_zoll}" '
        f'Memo="{memo}">'
        f'<BREITENAUFBAU AnzahlTeilRapporte="1" Formel="a" Hauptrapport="-1">'
        f'<TEILRAPPORT breite="{breite}"/></BREITENAUFBAU>'
        f'{barren}'
        f'</PROCADMUSTER>'
    )

    Path(output_path).write_text(xml, encoding="utf-8")
    print(f"Saved XML: {output_path}  (barrenzahl={barrenzahl}, laenge={laenge}, "
          f"kg_pattern={'yes' if kg_pattern else 'no'})")
    return output_path


if __name__ == "__main__":
    create_el_xml_2("msr_el_2.xml", 
                    muster_name='FF',
                    maschinen_name='RDPJ_6/2_EL',
                    muster_datum='15.07.2026',
                    muster_laenge=2128,
                    feinheit='24',
                    provided_on='29.07.2026',
                    mc_breite_zoll=int(6624/24),
                    breite=6624,
                    barrenzahl=8,
                    barrentyp=[0, 0, 1, 1, 1, 1, 0, 0],
                    zul_max_kg = [9, 9 , 9, 9, 9, 9, 9, 9],
                    zul_min_kg = [0, 0 , 0, 0, 0, 0, 0, 0],
                    max_versatzsprung = [3, 3 , 3, 3, 3, 3, 3, 3],
                    min_versatzsprung = [0, 0 , 0, 0, 0, 0, 0, 0],
                    max_ueberlegungssprung = [1, 1 , 1, 1, 1, 1, 1, 1],
                    min_ueberlegungssprung = [0, 0 , 0, 0, 0, 0, 0, 0],
                    laenge=2128, 
                    kg_pattern = [
                        [[0, 1], [1, 1], [3, 2], [2, 2]],
                        [[3, 2], [2, 2], [0, 1], [1, 1]],
                        [[1, 0], [1, 1], [1, 2], [1, 1]],
                        [[1, 0], [1, 1], [1, 2], [1, 1]],
                        [[1, 1], [1, 0], [1, 1], [1, 2]],
                        [[1, 1], [1, 2], [1, 1], [1, 0]],
                        [[1, 1], [1, 0], [1, 1], [1, 2], [1, 1], [1, 0], [3, 3], [3, 4]],
                        [[3, 3], [3, 4], [3, 3], [3, 2], [3, 3], [3, 4], [1, 1], [1, 0]],
                    ])
