"""Convert a FC zip/folder into a .kmo file.

A .kmo is simply a ZIP archive whose entries live at the ROOT (no folder prefix)
and are deflate-compressed, e.g.:
    keys.xml
    msr_el.xml
    msr_jac.xml

FC_2.zip stores them under a "FC_2/" folder, so we strip the folder and
re-pack the files at the archive root.
"""

import zipfile
from pathlib import Path



def zip_to_kmo(src_zip, out_kmo):
    """Repackage a source zip into a .kmo with all files at the archive root."""
    with zipfile.ZipFile(src_zip) as zin, \
            zipfile.ZipFile(out_kmo, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name  # drop any folder prefix
            zout.writestr(name, zin.read(info.filename))
    print(f"Created {out_kmo} from {src_zip}")
    return out_kmo


def folder_to_kmo(src_folder, out_kmo):
    """Pack every file in a folder (non-recursive) into a .kmo at the root.
    Skips .kmo files, so out_kmo can live inside src_folder (KMO/<code>/<code>.kmo)."""
    src_folder = Path(src_folder)
    with zipfile.ZipFile(out_kmo, "w", zipfile.ZIP_DEFLATED) as zout:
        for f in sorted(src_folder.iterdir()):
            if f.is_file() and f.suffix.lower() != ".kmo":
                zout.write(f, arcname=f.name)
    print(f"Created {out_kmo} from folder {src_folder}")
    return out_kmo
