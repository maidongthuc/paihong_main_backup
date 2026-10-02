import os
from typing import Any
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from src.a1_file_svg import convert_to_svg
from src.a1_5_use_to_path import convert
from src.a2_bake_path import bake_svg
from src.a3_change_stroke import change_stroke
from src.a3_5_delete_big_quads import clean_svg
from src.a4_svg_to_image import svg_to_png_with_size
from src.a5_fill_enclosed import fill_enclosed
from src.a5_label_regions import label_regions
from src.a6_group_paths_by_region import process_file
from src.a7_crop_svg import crop_svg


app = FastAPI(title="SVG Processing API")


class ProcessRequest(BaseModel):
    file_path: str       # path to the customer's file
    product_code: str    # product code


class ApiResponse(BaseModel):
    status: str              # "success" | "error"
    data: Any | None = None
    message: str = ""


def api_response(status: str, data: Any = None, message: str = "", http_code: int = 200):
    """Always return the {status, data, message} envelope."""
    return JSONResponse(
        status_code=http_code,
        content=ApiResponse(status=status, data=data, message=message).model_dump(),
    )


@app.get("/")
def health():
    return api_response("success", data={"alive": True}, message="service ok")


@app.post("/split_regions")
def split_regions(req: ProcessRequest):
    # check that the file exists
    if not os.path.exists(req.file_path):
        return api_response("error", message=f"File not found: {req.file_path}",
                            http_code=404)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    OUTPUT_SVG = os.path.join(out_dir, f"{req.product_code}")

    list_svg = convert_to_svg(req.file_path, OUTPUT_SVG)
    list_region = []
    for svg_file in list_svg:
        convert(svg_file, svg_file)  # convert <use> to <path>
        bake_svg(svg_file, svg_file)  # bake transforms into <path>
        change_stroke(svg_file, svg_file)
        clean_svg(svg_file, svg_file)
        svg_to_png_with_size(svg_file, svg_file.replace(".svg", ".png"), dpi=72)
        fill_enclosed(svg_file.replace(".svg", ".png"), svg_file.replace(".svg", ".png"))  # fill enclosed areas with white
        label_regions(svg_file.replace(".svg", ".png"), svg_file.replace(".svg", ".png"))  # label regions
        saved_files = process_file(svg_file, svg_file.replace(".svg", ".png"))
        for saved_file in saved_files:
            crop_svg(saved_file, saved_file)  # crop the svg to the bounding box of the paths
            list_region.append(saved_file)


    # return absolute paths for every produced svg
    list_region = [os.path.abspath(str(region)) for region in list_region]
    list_svg_abs = [os.path.abspath(str(p)) for p in list_svg]
    return api_response("success", data={"list_svg": list_svg_abs, "list_region": list_region},
                        message="Split regions successfully")


if __name__ == "__main__":
    import uvicorn
    # reload=True requires passing the app as an import string "module:app",
    # not the app object -> use "api:app".
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
