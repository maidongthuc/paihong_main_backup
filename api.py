import functools
import mimetypes
import os
import traceback
import re
import shutil
import urllib.request
from urllib.parse import quote, urlparse, urlsplit, urlunsplit
from datetime import datetime
from PIL import Image
import secrets
from typing import Any, Dict
import pandas as pd
from filelock import FileLock, Timeout
from fastapi import Body, FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, conint, conlist, model_validator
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
from src.a21_predict import predict_and_process
from src.a10_rotate import rotate_longest_path_to_horizontal, rotate_svg_by_angle
from src.a24_delete_paths import delete_paths
from src.a24_remove_anchor import remove_anchors
from src.a23_predict_anchor import predict_anchor
from src.a31_color_path import color_paths
from src.a8_extract_feature import process_svg
from src.train_2 import train
from src.a16_train_anchor import train_anchor
from src.a14_dataset_anchor import svg_to_rows, CSV_HEADER
from src.a22_predict_yolo import predict_yolo
from typing import Literal, Optional
from src.a32_process_svg import analyze_and_split
from src.a33_calculate_size import calculate_pixel_value, svg_to_image_wh
from src.a34_change_color_channel import change_color_channel_3
from src.a16_5_process_point_2 import scale_points_to_image
from pathlib import Path
from src.a35_change_color import change_color
from src.a36_paint_color import paint_regions, REGION_COLORS
from src.a37_expand_pixel import expand_image, shrink_image
from src.d4_color import PALETTE
from src.a38_change_neighbor import recolor_by_neighbor
from src.a39_copy_color import copy_color_to_black
from src.a41_red_tiles import red_lines_to_tiles
from src.a42_remove_hidden_paths import remove_hidden_paths
import xml.etree.ElementTree as ET
from src.a40_merge import merge_images
from src.a15_process_line import process_line
from src.a32_maping import process_image
from src.c1_creat_file_P import build_P
from src.c2_label_P import apply_titles, build_fc
from src.c3_replace_number import replace_number, flip_left_right
from src.c3_h_auto_job import remap_colors_upscale, remap_colors_upscale_2d
from src.c4_shift_rows import shift_odd_rows, shift_row_blocks
from src.c4_combile_JC import interleave_columns
from src.c8_creat_file_kmo_1 import to_1bit
from src.c9_creat_file_kmo_2 import create_jacquard_xml
from src.c10_creat_file_kmo_3 import zip_to_kmo, folder_to_kmo
from src.c9_create_el_xml import create_el_xml
from src.c9_create_el_xml_2 import create_el_xml_2
from src.d1_baobien_1001 import baobien_10_01, baobien_10_01_back
from src.d2_baobien_1012 import baobien_10_12, baobien_10_12_back
from src.d12_baobien_types import TYPE_RECIPES, baobien_by_type, merge_even_odd_cols, type_name
from pydantic import Field
from src.nesting_p import LAYOUT_STRATEGIES, create_files_p_nesting
from src.nesting_p.file_p_renderer import unsupported_code_chars
from src.a16_processing_point import join_near_paths, paths_to_vlines

from contextlib import asynccontextmanager
from src import model_cache
from src.a21_predict import warmup as warmup_path_model
from src.a23_predict_anchor import warmup as warmup_anchor_model
from src.a22_predict_yolo import warmup as warmup_yolo


def model_path_of(model_type: str) -> str:
    return os.path.join(MODELS_DIR, f"{model_type}.pt")


def warmup_model(model_type: str):
    """Load models/<type>.pt vào cache + chạy thử 1 lần."""
    path = model_path_of(model_type)
    if model_type == "ANCHOR":
        warmup_anchor_model(path)
    else:
        warmup_path_model(path)


def preload_models():
    """Load sẵn mọi model khi worker khởi động -> request đầu tiên không phải chờ."""
    import time
    t0 = time.time()
    for t in TRAIN_TYPES:
        try:
            warmup_model(t)
        except FileNotFoundError:
            print(f"[preload] skip {t}: {model_path_of(t)} not found")
        except Exception as e:
            print(f"[preload] {t} failed: {type(e).__name__}: {e}")
    try:
        warmup_yolo()
    except Exception as e:
        print(f"[preload] YOLO failed: {type(e).__name__}: {e}")
    print(f"[preload] pid {os.getpid()}: {len(model_cache.loaded())} models ready "
          f"on {model_cache.DEVICE} in {time.time() - t0:.1f}s")


@asynccontextmanager
async def lifespan(app):
    preload_models()      # chạy 1 lần cho MỖI worker process
    yield


app = FastAPI(title="SVG Processing API", lifespan=lifespan)

STROKE_WIDTH = None

class ProcessRequest(BaseModel):
    url_path: str       # path to the customer's file
    product_code: str    # product code


class RotateRequest(BaseModel):
    url_svg: str        # path to the SVG file to rotate
    product_code: str    # product code


class TrainDbRequest(BaseModel):
    url_svg: str           # path to the SVG file
    index_list: list[int]    # indices of the paths used to build the train database
    type: str                # loại model/dataset -> mỗi type ghi vào 1 CSV riêng


class TrainDbAnchorRequest(BaseModel):
    url_svg: str                       # path to the SVG file
    # mỗi anchor được định danh bằng cặp [path_index, point_index]
    index_list: list[tuple[int, int]]    # (path_index, point_index) được gán label 1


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


def rand_hex(n: int = 6) -> str:
    """Sinh chuỗi hex ngẫu nhiên n ký tự để tránh trùng tên file."""
    return secrets.token_hex((n + 1) // 2)[:n]


# ============================================================
# DA LUONG / NHIEU NGUOI DUNG
#   - file_lock: khoa giua cac thread VA cac worker process (uvicorn --workers N)
#   - lock_by_product: request cung product_code chay lan luot (output dat ten
#     theo product_code), khac product_code van chay song song
#   - append_csv: ghi noi tiep CSV an toan khi nhieu request cung ghi
# ============================================================
LOCK_DIR = "locks"
os.makedirs(LOCK_DIR, exist_ok=True)


def file_lock(name: str, timeout: float = -1) -> FileLock:
    """timeout = -1: cho den khi lay duoc khoa; 0: khong cho (raise Timeout)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return FileLock(os.path.join(LOCK_DIR, f"{safe}.lock"), timeout=timeout)


def lock_by_product(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        req = kwargs.get("req", args[0] if args else None)
        code = (getattr(req, "product_code", None)
                or getattr(req, "code_product", None) or "").strip()
        if not code:
            return func(*args, **kwargs)
        with file_lock(f"product_{code}"):
            return func(*args, **kwargs)
    return wrapper


def append_csv(df: pd.DataFrame, out_csv: str):
    """Ghi noi tiep df vao cuoi out_csv (tao header neu file chua co)."""
    with file_lock(f"csv_{os.path.basename(out_csv)}"):
        file_exists = os.path.exists(out_csv) and os.path.getsize(out_csv) > 0
        df.to_csv(out_csv, mode="a", header=not file_exists, index=False)


def download_image(url: str, name: str, out_dir: str = "output_6/downloads") -> str:
    """
    Tải file từ url về out_dir/<name><đuôi>, trả về đường dẫn local.
    name không cần đuôi: đuôi lấy từ url (vd .pdf/.dxf/.svg/.png),
    nếu url không có đuôi thì đoán từ Content-Type của response.
    """
    os.makedirs(out_dir, exist_ok=True)
    # Encode khoảng trắng / ký tự đặc biệt trong url (giữ nguyên các %xx đã encode sẵn)
    parts = urlsplit(url.strip())
    url = urlunsplit((
        parts.scheme,
        parts.netloc,
        quote(parts.path, safe="/%:@!$&'()*+,;="),
        quote(parts.query, safe="=&%:/?@!$'()*+,;"),
        quote(parts.fragment, safe="%"),
    ))
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "Accept": "*/*",
    })
    # Không đi qua proxy: urllib không hiểu no_proxy dạng CIDR (10.0.0.0/8)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req) as resp:
        ext = os.path.splitext(urlparse(resp.geturl()).path)[1]
        if not ext:
            ctype = resp.headers.get("Content-Type", "").split(";")[0].strip()
            ext = mimetypes.guess_extension(ctype) or ""
        ext = re.sub(r"[^a-z0-9.]", "", ext.lower())
        path = os.path.join(out_dir, f"{name}{ext}")
        with open(path, "wb") as f:
            shutil.copyfileobj(resp, f)
    return path


@app.get("/")
def health():
    return api_response("success", data={"alive": True}, message="service ok")



@app.post("/api/v1/split_regions", tags=["SVG"])
@lock_by_product
def split_regions(req: ProcessRequest):

    print(f"Split regions for product_code: {req.product_code}, url_path: {req.url_path}")
    # đuôi file (.pdf / .dxf) tự lấy theo url -> convert_to_svg chọn đúng converter
    file_path = download_image(req.url_path, f"{req.product_code}_split")
    # check that the file exists
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    OUTPUT_SVG = os.path.join(out_dir, f"{req.product_code}")

    list_svg = convert_to_svg(file_path, OUTPUT_SVG)
    list_svg_abs = [os.path.abspath(str(p)) for p in list_svg]

    list_region = []
    try:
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
    except Exception as e:
        # Buoc split loi -> van tra ve file svg, list_region rong
        traceback.print_exc()
        return api_response("success", data={"list_svg": list_svg_abs, "list_region": []},
                            message=f"Converted to SVG; split regions failed: {type(e).__name__}: {e}")

    # return absolute paths for every produced svg
    list_region = [os.path.abspath(str(region)) for region in list_region]

    print(list_region)
    return api_response("success", data={"list_svg": list_svg_abs, "list_region": list_region},
                        message="Split regions successfully")



@app.post("/api/v1/rotate_svg", tags=["SVG"])
@lock_by_product
def rotate_svg(req: RotateRequest):
    """
    Rotate an SVG file by an angle and save the result to the output directory.
    """
    # Download the SVG file from the URL
    file_path = download_image(req.url_svg, f"{req.product_code}_rotate")
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, f"{req.product_code}_rotated_{rand_hex(6)}.svg")

    result_delete = predict_and_process(
        path_svg=file_path,
        model_path="models/ROTATE_REMOVE_PATH.pt",
        threshold=0.9,
    )
    delete_paths(file_path, out_path, result_delete)

    result = predict_and_process(
        path_svg=out_path,
        model_path="models/ROTATE.pt",
        threshold=0.9,
    )
    # model không detect được path nào -> trả về image ban đầu
    if not result:
        shutil.copy(file_path, out_path)
        return api_response(
            "success",
            data={
                "input_file": os.path.abspath(file_path),
                "output_file": os.path.abspath(out_path),
                "deleted_paths": [],
            },
            message="No path detected; returned original SVG.",
        )
    rotate_longest_path_to_horizontal(out_path, result, out_path)


    class_id = predict_yolo(out_path)
    if class_id == 0:
        rotate_svg_by_angle(
            svg_in=out_path,
            angle=180,
            svg_out=out_path,
        )
    else:
        rotate_svg_by_angle(
            svg_in=out_path,
            angle=0,
            svg_out=out_path,
        )

    out_path = os.path.abspath(out_path)

    return api_response(
        "success",
        data={
            "input_file": os.path.abspath(file_path),
            "output_file": out_path,
            "deleted_paths": result_delete,
        },
        message="Rotate SVG endpoint ready; rotation logic is still a TODO.",
    )



@app.post("/api/v1/delete_paths", tags=["SVG"])
@lock_by_product
def delete_paths_endpoint(req: RotateRequest):
    """
    Delete paths from an SVG file by their indices and save the result to the output directory.
    """
    file_path = download_image(req.url_svg, f"{req.product_code}_delete_paths")
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{req.product_code}_deleted_{rand_hex(6)}.svg")

    result_delete = predict_and_process(
        path_svg=file_path,
        model_path="models/REMOVE_PATH.pt",
        threshold=0.9,
    )
    delete_paths(file_path, out_path, result_delete)

    out_path = os.path.abspath(out_path)

    return api_response(
        "success",
        data={
            "input_file": file_path,
            "output_file": out_path,
            "deleted_paths": result_delete,
        },
        message="Delete paths endpoint ready.",
    )


@app.post("/api/v1/delete_anchors", tags=["SVG"])
@lock_by_product
def delete_anchors_endpoint(req: RotateRequest):
    """
    Delete anchor paths from an SVG file by their indices and save the result to the output directory.
    """
    file_path = download_image(req.url_svg, f"{req.product_code}_delete_anchors")
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{req.product_code}_deleted_anchors_{rand_hex(6)}.svg")

    result_delete = predict_anchor(file_path, "models/ANCHOR.pt", 0.9)

    remove_anchors(file_path, result_delete, out_path)

    out_path = os.path.abspath(out_path)

    return api_response(
        "success",
        data={
            "input_file": file_path,
            "output_file": out_path,
            "deleted_paths": result_delete,
        },
        message="Delete anchors endpoint ready.",
    )

class RemoveHiddenRequest(BaseModel):
    product_code: str
    url_svg: str


@app.post("/api/v1/remove_hidden_paths", tags=["SVG"])
@lock_by_product
def remove_hidden_paths_endpoint(req: RemoveHiddenRequest):
    """
    Xoa cac path nam duoi (bi path ve sau de trung len). Tra ve duong dan SVG ket qua.
    """
    try:
        file_path = download_image(req.url_svg, f"{req.product_code}_remove_hidden")
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output_6"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{req.product_code}_remove_hidden.svg")

    try:
        removed = remove_hidden_paths(file_path, out_path)
    except ET.ParseError as e:
        return api_response("error",
                            message=f"url_svg is not a valid SVG file ({os.path.basename(file_path)}): {e}",
                            http_code=400)

    return api_response(
        "success",
        data={"path_svg": os.path.abspath(out_path), "removed_paths": removed},
        message=f"Removed {len(removed)} hidden path(s).",
    )


class GreenVlinesRequest(BaseModel):
    product_code: str
    url_svg: str
    # 2 path xanh co diem dau/cuoi cach nhau <= join_tol (don vi SVG) -> noi thanh 1 path
    join_tol: float = Field(default=1.0, ge=0)


@app.post("/api/v1/green_to_vlines", tags=["SVG"])
@lock_by_product
def green_to_vlines_endpoint(req: GreenVlinesRequest):
    """
    Moi path mau xanh la (#00ff00) -> 1 duong thang dung tai tam bbox.
    Cac path mau khac giu nguyen. Tra ve duong dan SVG ket qua.
    """
    try:
        file_path = download_image(req.url_svg, f"{req.product_code}_green_vlines")
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output_6"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{req.product_code}_green_vlines.svg")
    joined_path = os.path.join(out_dir, f"{req.product_code}_green_joined.svg")

    # Buoc 1: noi cac path xanh co dau/cuoi gan nhau (<= join_tol) thanh 1 path
    joins = join_near_paths(file_path, joined_path, color="#00ff00", tol=req.join_tol)
    # Buoc 2: moi path xanh -> 1 duong thang dung
    paths_to_vlines(joined_path, out_path, color="#00ff00")

    return api_response(
        "success",
        data={"path_svg": os.path.abspath(out_path),
              "joined_svg": os.path.abspath(joined_path),
              "joins": joins},
        message=f"Joined {joins} green path(s); green paths converted to vertical lines.",
    )


@app.post("/api/v1/color_paths", tags=["SVG"])
@lock_by_product
def color_paths_endpoint(req: RotateRequest):
    """
    Color paths from an SVG file by their indices and save the result to the output directory.
    """
    file_path = download_image(req.url_svg, f"{req.product_code}_color_paths")
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{req.product_code}_colored_{rand_hex(6)}.svg")

    result = predict_and_process(
        path_svg=file_path,
        model_path="models/COLOR_BLUE.pt",
        threshold=0.9,
    )
    color_paths(file_path, result, (174, 20, 174), out_path, STROKE_WIDTH)

    result = predict_and_process(
        path_svg=file_path,
        model_path="models/COLOR_RED.pt",
        threshold=0.9,
    )
    color_paths(out_path, result, (255, 0, 0), out_path, STROKE_WIDTH)

    result = predict_and_process(
        path_svg=file_path,
        model_path="models/COLOR_GREEN.pt",
        threshold=0.9,
    )
    color_paths(out_path, result, (0, 255, 0), out_path, STROKE_WIDTH)

    out_path = os.path.abspath(out_path)

    return api_response(
        "success",
        data={
            "output_file": out_path,
            },
        message="Color paths endpoint ready.",
    )



class TrainDbColorRequest(BaseModel):
    url_svg: str                                # path to the SVG file
    blue: list[int] = []                        # index path -> label 1 trong COLOR_BLUE.csv
    red: list[int] = []                         # index path -> label 1 trong COLOR_RED.csv
    green: list[int] = []                       # index path -> label 1 trong COLOR_GREEN.csv

    model_config = {"json_schema_extra": {"example": {
        "url_svg": "http://host/files/abc.svg",
        "blue": [3, 7],
        "red": [12],
        "green": [20, 21],
    }}}


@app.post("/api/v1/create_train_db_color", tags=["SVG"])
@lock_by_product
def create_train_db_color_endpoint(req: TrainDbColorRequest):
    """
    Tu 1 SVG + 3 list index (blue / red / green) -> ghi noi tiep vao
    output/COLOR_BLUE.csv, output/COLOR_RED.csv, output/COLOR_GREEN.csv.
    """
    # ten file -> svg_id: phai khac nhau moi lan de train chia train/valid theo SVG
    file_path = download_image(req.url_svg, f"COLOR_{rand_hex(8)}")
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    # extract feature 1 lan, dung chung cho ca 3 database
    feats = process_svg(file_path)
    if not feats:
        return api_response("error", message="No paths found in SVG",
                            http_code=400)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(feats)
    path_idx = df["path_id"].astype(str).str.rsplit("_p", n=1).str[-1].astype(int)

    databases = {}
    for color, index_list in (("BLUE", req.blue), ("RED", req.red), ("GREEN", req.green)):
        out_csv = os.path.join(out_dir, f"COLOR_{color}.csv")
        df_color = df.copy()
        df_color["label"] = path_idx.isin(set(index_list)).astype(int)

        # svg mới -> ghi nối tiếp bên dưới, không xoá cái cũ
        append_csv(df_color, out_csv)

        databases[f"COLOR_{color}"] = {
            "output_csv": os.path.abspath(out_csv),
            "num_labeled": int(df_color["label"].sum()),
        }

    return api_response(
        "success",
        data={
            "input_file": file_path,
            "svg_id": str(df["svg_id"].iloc[0]),
            "num_paths": len(df),
            "databases": databases,
        },
        message="Create color train DB successfully.",
    )


@app.post("/api/v1/create_train_db", tags=["SVG"])
@lock_by_product
def create_train_db_endpoint(req: TrainDbRequest):
    """
    Build a train database for an SVG file from the given path indices.
    """
    # ten file -> svg_id: phai khac nhau moi lan de train chia train/valid theo SVG
    file_path = download_image(req.url_svg, f"{req.type}_{rand_hex(8)}")
    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    # mỗi type -> 1 CSV riêng (làm sạch tên để tránh ký tự lạ / path traversal)
    safe_type = re.sub(r"[^A-Za-z0-9_-]", "_", req.type).strip("_") or "default"

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"{safe_type}.csv")

    # extract feature cho từng <path> trong svg
    feats = process_svg(file_path)
    if not feats:
        return api_response("error", message="No paths found in SVG",
                            http_code=400)

    # gán label: path có index nằm trong index_list -> 1, còn lại -> 0
    index_set = set(req.index_list)
    for f in feats:
        idx = int(str(f["path_id"]).rsplit("_p", 1)[-1])
        f["label"] = 1 if idx in index_set else 0

    df = pd.DataFrame(feats)

    # svg mới -> ghi nối tiếp bên dưới, không xoá cái cũ
    append_csv(df, out_csv)

    out_csv = os.path.abspath(out_csv)

    return api_response(
        "success",
        data={
            "input_file": file_path,
            "type": safe_type,
            "output_csv": out_csv,
            "num_paths": len(df),
            "num_labeled": int(df["label"].sum()),
        },
        message="Create train DB successfully.",
    )



@app.post("/api/v1/create_train_db_anchor", tags=["SVG"])
@lock_by_product
def create_train_db_anchor_endpoint(req: TrainDbAnchorRequest):
    """
    Build an anchor train database for an SVG file from the given anchor indices.
    Mỗi dòng là 1 anchor point; index_list = cặp (path_index, point_index).
    """
    # ten file -> cot "file": phai khac nhau moi lan, neu trung thi cac SVG bi
    # gop chung polyline (theo file + path_index) khi sinh feature luc train
    file_path = download_image(req.url_svg, f"ANCHOR_{rand_hex(8)}")

    if not os.path.exists(file_path):
        return api_response("error", message=f"File not found: {file_path}",
                            http_code=404)

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "ANCHOR.csv")

    # tách anchor point từ mỗi <path> trong svg (mỗi anchor 1 dòng)
    rows = svg_to_rows(file_path)
    if not rows:
        return api_response("error", message="No anchors found in SVG",
                            http_code=400)

    # gán label: anchor có (path_index, point_index) nằm trong index_list -> 1
    index_set = {tuple(pair) for pair in req.index_list}
    label_pos = CSV_HEADER.index("label")
    path_pos = CSV_HEADER.index("path_index")
    point_pos = CSV_HEADER.index("point_index")
    for row in rows:
        key = (row[path_pos], row[point_pos])
        row[label_pos] = 1 if key in index_set else 0

    df = pd.DataFrame(rows, columns=CSV_HEADER)

    # svg mới -> ghi nối tiếp bên dưới, không xoá cái cũ
    append_csv(df, out_csv)

    out_csv = os.path.abspath(out_csv)

    return api_response(
        "success",
        data={
            "input_file": file_path,
            "output_csv": out_csv,
            "num_anchors": len(df),
            "num_labeled": int(df["label"].sum()),
        },
        message="Create anchor train DB successfully.",
    )



TRAIN_TYPES = [
    "ROTATE", "ROTATE_REMOVE_PATH", "REMOVE_PATH",
    "COLOR_RED", "COLOR_BLUE", "COLOR_GREEN",
    "ANCHOR",
]


MODELS_DIR = "models"
MODELS_BACKUP_DIR = "models_backup"
TRAIN_TMP_DIR = os.path.join("output", "tmp_train")


def backup_model(model_type: str) -> Optional[str]:
    """Copy models/<type>.pt -> models_backup/<type>_<n>.pt (n = so tiep theo).
    Tra ve duong dan backup, hoac None neu chua co model chinh."""
    src = os.path.join(MODELS_DIR, f"{model_type}.pt")
    if not os.path.exists(src):
        return None
    os.makedirs(MODELS_BACKUP_DIR, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(model_type)}_(\d+)\.pt$")
    nums = [int(m.group(1)) for f in os.listdir(MODELS_BACKUP_DIR)
            if (m := pattern.match(f))]
    dst = os.path.join(MODELS_BACKUP_DIR, f"{model_type}_{max(nums, default=0) + 1}.pt")
    shutil.copy2(src, dst)
    return os.path.abspath(dst)


class TrainSvgRequest(BaseModel):
    types: Optional[list[str]] = None   # None -> train het TRAIN_TYPES
    epochs: Optional[int] = 200

    model_config = {"json_schema_extra": {"example": {"types": TRAIN_TYPES, "epochs": 200}}}


@app.post("/api/v1/train_svg", tags=["SVG"])
@lock_by_product
def train_svg_endpoint(req: TrainSvgRequest):
    """Train lan luot tung database -> luu model models/<TYPE>.pt
    (model cu duoc backup sang models_backup/<TYPE>_<n>.pt)."""
    types = req.types or TRAIN_TYPES
    unknown = [t for t in types if t not in TRAIN_TYPES]
    if unknown:
        return api_response("error",
                            message=f"Unknown types: {', '.join(unknown)} "
                                    f"(expected: {', '.join(TRAIN_TYPES)})",
                            http_code=400)

    os.makedirs(MODELS_DIR, exist_ok=True)
    results = []
    for t in types:
        csv_path = os.path.join("output", f"{t}.csv")
        model_path = os.path.join(MODELS_DIR, f"{t}.pt")
        print(f"=== train_svg: {t} | {csv_path} -> {model_path} ===")

        if not os.path.exists(csv_path):
            results.append({"type": t, "status": "error",
                            "message": f"Database not found: {csv_path}"})
            continue

        # moi type chi 1 request duoc train tai 1 thoi diem
        train_lock = file_lock(f"train_{t}", timeout=0)
        try:
            train_lock.acquire()
        except Timeout:
            results.append({"type": t, "status": "error",
                            "message": f"{t} is being trained by another request."})
            continue

        tag = rand_hex(8)
        snapshot_csv = os.path.join(TRAIN_TMP_DIR, f"{t}_{tag}.csv")
        tmp_model = os.path.join(TRAIN_TMP_DIR, f"{t}_{tag}.pt")
        try:
            # chup lai CSV (dang co request khac ghi them thi cho ghi xong)
            os.makedirs(TRAIN_TMP_DIR, exist_ok=True)
            with file_lock(f"csv_{os.path.basename(csv_path)}"):
                shutil.copy2(csv_path, snapshot_csv)

            # train ra file tam -> model chinh van dung duoc trong luc train
            if t == "ANCHOR":
                metrics = train_anchor(path_csv=snapshot_csv, path_model_anchor=tmp_model,
                                       epochs=req.epochs or 200)
            else:
                metrics = train(path_database=snapshot_csv, path_model=tmp_model,
                                epochs=req.epochs or 200)

            backup_path = backup_model(t)   # backup model cu truoc khi ghi de
            if backup_path:
                print(f"Backup: {model_path} -> {backup_path}")
            os.replace(tmp_model, model_path)   # atomic: predict khong doc phai file do dang
            metrics["path_model"] = os.path.abspath(model_path)
            # worker nay: nap model moi ngay. Worker khac: tu thay file doi o request ke tiep.
            try:
                warmup_model(t)
            except Exception as e:
                print(f"[train_svg] reload {t} failed: {type(e).__name__}: {e}")

            results.append({"type": t, "status": "success",
                            "database": os.path.abspath(csv_path),
                            "backup": backup_path, **metrics})
        except Exception as e:
            results.append({"type": t, "status": "error", "message": str(e)})
        finally:
            for f in (snapshot_csv, tmp_model):
                if os.path.exists(f):
                    os.remove(f)
            train_lock.release()

    n_ok = sum(r["status"] == "success" for r in results)
    return api_response(
        "success" if n_ok == len(results) else "error",
        data={
            "files": [r["path_model"] for r in results if r["status"] == "success"],
            "results": results,
        },
        message=f"Trained {n_ok}/{len(results)} models.",
        http_code=200 if n_ok else 500,
    )


class SpecsRequest(BaseModel):
    product_code: str    # product code
    url_svg: str
    w_pixels: int
    h_pixels: int



@app.post("/api/v1/smart_s", tags=["PIXEL"])
@lock_by_product
def smart_s(req: SpecsRequest):
    os.makedirs("output_6", exist_ok=True)
    print(f"URL SVG          : {req.url_svg}")
    print(f"Image size       : {req.w_pixels} x {req.h_pixels} pixels")

    path_svg = download_image(req.url_svg, f"{req.product_code}_smart_s")
    work_dir = os.path.join("output_6", "tmp", f"smart_s_{rand_hex(8)}")   # file tam rieng moi request
    os.makedirs(work_dir, exist_ok=True)
    colors, files = analyze_and_split(path_svg, attr="stroke")
    w_pixels, h_pixels = req.w_pixels, req.h_pixels   # kich thuoc anh do client truyen vao (khong tinh)

    images = []            # mọi ảnh PNG đã tạo (theo thứ tự tạo)
    images_by_color = {}   # màu -> {original, image}

    for color, file in zip(colors, files):
        print(f"Color: {color}  ->  File: {file}")
        original_png = f"output_6/image_{req.product_code}_{color}_original.png"
        result_png = f"output_6/image_{req.product_code}_{color}.png"
        images_by_color[color] = {
            "original": os.path.abspath(original_png),
            "image": os.path.abspath(result_png),
        }

        svg_to_image_wh(file, original_png, width=w_pixels, height=h_pixels)
        change_color_channel_3(original_png, color)
        images.append(original_png)
        if color == "#ae14ae":  # blue -> crop whitespace
            png_out_0000ff = str(Path(file).with_suffix(".png"))
            svg_to_image_wh(file, png_out_0000ff, w_pixels, h_pixels)
            out_1 = change_color(png_out_0000ff, "#ae14ae")
            painted = os.path.join(work_dir, "output_painted.png")
            painted_2 = os.path.join(work_dir, "output_painted_2.png")
            out_2 = paint_regions(out_1, painted)
            expand_image(painted, 1, painted)
            NEIGHBOR_MAP = {
                (PALETTE[0], (174, 20, 174)): PALETTE[4],   # #ae14ae
            }

            result = recolor_by_neighbor(painted, painted_2, NEIGHBOR_MAP)
            shrink_image(painted_2, 1, painted_2)
            copy_color_to_black(
                    painted_2,
                    result_png,
                    target_rgb=(255, 225, 25),
                    fill_rgb=(174, 20, 174),   # #ae14ae
                )
            images.append(result_png)
            continue
        elif color == "#00ff00":  # black -> crop whitespace
            paths_to_vlines(file, file.replace(".svg", "_point.svg"))
            scale_points_to_image( file.replace(".svg", "_point.svg"), result_png, w_pixels=w_pixels, h_pixels=h_pixels, color=color)
            images.append(result_png)
            continue
        elif color == "#000000":  # red -> crop whitespace
            scale_points_to_image( file, result_png, w_pixels=w_pixels, h_pixels=h_pixels, color=color)
            process_line(result_png, result_png)
            images.append(result_png)
            continue
        else:
            scale_points_to_image( file, result_png, w_pixels=w_pixels, h_pixels=h_pixels, color=color)
            images.append(result_png)
        # elif color == "#ff0000":  # black -> crop whitespace:
        #     scale_points_to_image( file, result_png, w_pixels=w_pixels, h_pixels=h_pixels, color=color)
        #     images.append(result_png)
        #     continue
        # else:
        #     scale_points_to_image( file, result_png, w_pixels=w_pixels, h_pixels=h_pixels, color=color)
        #     process_line(result_png, result_png)
        #     images.append(result_png)
            
    # list_files = [f"output_6/image_{color}.png" for color in colors]
    # merge_images(list_files, "output_6/output_merged.png")

    # list_files_original = [f"output_6/image_{color}_original.png" for color in colors]
    # merge_images(list_files_original, "output_6/output_merged_original.png")

    shutil.rmtree(work_dir, ignore_errors=True)

    # đường dẫn tuyệt đối, bỏ trùng nhưng giữ thứ tự
    images = list(dict.fromkeys(os.path.abspath(p) for p in images))


    print(f"Smart S processed successfully. Output images: {images}")
    return api_response(
        "success",
        data={
            # "path_svg": path_svg,
            # "width": w_pixels,
            # "height": h_pixels,
            # "colors": colors,
            # "files": [os.path.abspath(f) for f in files],
            "files": images,
            # "images_by_color": images_by_color,
        },
        message="Smart S processed successfully.",
    )

class MergeImagesRequest(BaseModel):
    product_code: str                              # product code
    list_url_images: list[str]                         # thứ tự từ dưới lên trên: [0] dưới cùng, [-1] trên cùng
    background: Literal["white", "black"] = "white"  # màu nền



@app.post("/api/v1/merge_images", tags=["PIXEL"])
@lock_by_product
def merge_images_endpoint(req: MergeImagesRequest):
    """
    Merge multiple images (each image is a colored line) into one image, stacked in LAYER order.

    image_paths[0] is at the BOTTOM, image_paths[-1] is at the TOP. The later image overlays
    the earlier one: if a pixel is the intersection of two images (multiple images have
    non-background pixels at that position), take the color of the topmost image (the one with
    the highest index). The background pixel of the top image does not obscure the bottom image.

    The merged image is saved to output_6/image_<product_code>_merged_<hex>.png.
    """

    list_paths = [download_image(url, f"{req.product_code}_merge_{i}") for i, url in enumerate(req.list_url_images)]
    if not list_paths: 
        return api_response("error", message="No images to merge", http_code=400)

    missing = [p for p in list_paths if not os.path.exists(p)]
    if missing:
        return api_response("error", message=f"File not found: {', '.join(missing)}",
                            http_code=404)

    out_dir = "output_6"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"image_{req.product_code}_merged_{rand_hex(6)}.png")

    try:
        merged_image_path = merge_images(list_paths, output_path=out_path,
                                         background=req.background)
    except Exception as e:
        return api_response("error", message=str(e), http_code=500)

    return api_response(
        "success",
        data={
            "files": [os.path.abspath(merged_image_path)]
            # "product_code": req.product_code,
            # "image_paths": [os.path.abspath(p) for p in list_paths],
            # "merged_image": os.path.abspath(merged_image_path),
        },
        message="Images merged successfully.",
    )

class RedTilesRequest(BaseModel):
    product_code: str
    url_image: str
    # so lo trang trong moi o: 1 -> o 3x3 (1 lo), 2 -> o 3x4 (2 lo xep doc)
    holes: Literal[1, 2] = 1


@app.post("/api/v1/red_tiles", tags=["PIXEL"])
@lock_by_product
def red_tiles_endpoint(req: RedTilesRequest):
    """
    Thay cac net mau do trong anh bang chuoi o (vien do, lo trang) lien tiep.
    holes = 1: o 3x3, 1 lo trang.  holes = 2: o 3x4, 2 lo trang xep doc.
    """
    try:
        image_path = download_image(req.url_image, f"{req.product_code}_red_tiles")
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)
    if not os.path.exists(image_path):
        return api_response("error", message=f"File not found: {image_path}",
                            http_code=404)

    os.makedirs("output_6", exist_ok=True)
    out_path = os.path.join("output_6", f"{req.product_code}_red_tiles.png")
    try:
        red_lines_to_tiles(image_path, out_path, only_tiles=True, holes=req.holes)
    except FileNotFoundError as e:
        return api_response("error", message=str(e), http_code=422)

    return api_response(
        "success",
        data={"files": [os.path.abspath(out_path)]},
        message="Red lines converted to red-white tiles.",
    )

class PaintRegionsRequest(BaseModel):
    product_code: str
    url_image: str


@app.post("/api/v1/paint_regions", tags=["PIXEL"])
@lock_by_product
def paint_regions_endpoint(req: PaintRegionsRequest):
    """
    To moi vung trang duoc bao kin boi net ve bang 1 mau rieng.
    Net ve va nen ben ngoai giu nguyen.
    """
    try:
        image_path = download_image(req.url_image, f"{req.product_code}_paint_regions")
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)
    if not os.path.exists(image_path):
        return api_response("error", message=f"File not found: {image_path}",
                            http_code=404)

    os.makedirs("output_6", exist_ok=True)
    out_path = os.path.join("output_6", f"{req.product_code}_paint_regions.png")
    try:
        paint_regions(image_path, out_path, border_color=(198, 234, 255),  # #c6eaff
                      colors=REGION_COLORS, min_area=5)  # bo qua vung < 5 px
    except FileNotFoundError as e:
        return api_response("error", message=str(e), http_code=422)

    return api_response(
        "success",
        data={"path_image": os.path.abspath(out_path)},
        message="Regions painted with distinct colors.",
    )

class CreateFileCRequest(BaseModel):
    product_code: str
    url_image: str  # path to the customer's file
    side: Optional[Literal["left", "right"]] = None  # None = tu xac dinh L/R bang template

@app.post("/api/v1/create_files_c", tags=["PIXEL"])
@lock_by_product
def create_files_c_endpoint(req: CreateFileCRequest):
    """
    Từ 1 ảnh, xác định bên L/R bằng template matching rồi tạo 4 file
    image_<product_code>_{L,R}.png + bản xoay 180 độ (_F), lưu vào output_6/.
    """

    image_path = download_image(req.url_image, f"{req.product_code}_create_c")

    if not os.path.exists(image_path):
        return api_response("error", message=f"File not found: {image_path}",
                            http_code=404)

    try:
        side = {"left": "L", "right": "R"}.get(req.side)
        saved = process_image(image_path, req.product_code, side=side)
    except FileNotFoundError as e:
        # thiếu ảnh template L/R (đường dẫn tương đối theo thư mục chạy server)
        return api_response("error", message=f"Template not found: {e}", http_code=500)

    if not saved:
        return api_response("error",
                            message="Cannot read image (see server log)",
                            http_code=422)

    saved = [os.path.abspath(p) for p in saved]
    # "L", "L_F", "R", "R_F" -> đường dẫn file
    prefix = f"image_{req.product_code}_"

    return api_response(
        "success",
        data={
            # "input_file": os.path.abspath(image_path),
            "files": saved,
            # "files_by_side": files_by_side,
        },
        message="Create files C successfully.",
    )

class CreateFilePRequest(BaseModel):
    product_code: str   
    url_l: str
    url_r: str
    url_l_f: str
    url_r_f: str                  
    wales_per_inch: Optional[float] = None
    courses_per_cm: Optional[float] = None
    courses_per_pixel: Optional[float] = None

@app.post("/api/v1/create_file_p", tags=["PIXEL"])
@lock_by_product
def create_file_p(req: CreateFilePRequest):

    
    code = (req.product_code or "").strip()
    print(f"Product code: {code}")

    print("=== create_file_p ===")
    print(f"Product code (*) : {req.product_code}")
    print(f"Wales per inch   : {req.wales_per_inch}")
    print(f"Courses per cm   : {req.courses_per_cm}")
    print(f"Courses per pixel: {req.courses_per_pixel}")


    # tải 4 ảnh từ url về local (đặt tên theo product_code để không trùng nhau)
    try:
        matches = {
            "L_F.png": download_image(req.url_l_f, f"{code}_create_p_L_F"),
            "L.png": download_image(req.url_l, f"{code}_create_p_L"),
            "R_F.png": download_image(req.url_r_f, f"{code}_create_p_R_F"),
            "R.png": download_image(req.url_r, f"{code}_create_p_R"),
        }
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)
    print("=== Found matching files in output_6 ===")
    print(matches['L_F.png'])
    build_P(
        path_P=f"output_6/{req.product_code}_P_1.png",
        path_L=str(matches['L.png']),
        path_R=str(matches['R.png']),
        path_L_F=str(matches['L_F.png']),
        path_R_F=str(matches['R_F.png']),
        wales_per_inch=req.wales_per_inch
    )
    build_P(
        path_P=f"output_6/{req.product_code}_P_2.png",
        path_L=str(matches['L.png']),
        path_R=str(matches['R.png']),
        path_L_F=str(matches['L.png']),
        path_R_F=str(matches['R.png']),
        wales_per_inch=req.wales_per_inch
    )
    apply_titles(id=code,
                image_main_path=f"output_6/{req.product_code}_P_1.png",
                output_path=f"output_6/{req.product_code}_P_1.png")
    apply_titles(id=code,
            image_main_path=f"output_6/{req.product_code}_P_2.png",
            output_path=f"output_6/{req.product_code}_P_2.png")
    return api_response(
        "success",
        data={
            "product_code": req.product_code,
            "files": [
                os.path.abspath(f"output_6/{req.product_code}_P_1.png"),
                os.path.abspath(f"output_6/{req.product_code}_P_2.png"),
            ],
        },
        message="Create file P successfully.",
    )


class CreateFilePV2Request(BaseModel):
    product_code: str = Field(
        description="[BAT BUOC] Ma so lieu: dat ten file output va dien vao 2 thanh ma so lieu (vd C95312QB). "
                    "Neu co ky tu khong co trong bang chu (dau cach, chu thuong co dau...) thi thanh ma de o trong va co canh bao."
    )
    url_l: str = Field(description="[BAT BUOC] URL file C chiec trai (anh xuat tu EAT, 1 pixel = 1 o)")
    url_r: str = Field(description="[BAT BUOC] URL file C chiec phai (anh xuat tu EAT, 1 pixel = 1 o)")
    layout_strategies: list[str] = Field(
        default=["default_1", "default_2", "default_3", "default_4"],
        description="[OPTIONAL - mac dinh: default_1, default_2, default_3, default_4] Cac cach xep, moi cach ra 1 file P: optimal | default_1 (cung chieu) | "
                    "default_2 (xen ke chieu, so le) | default_3 (xen ke chieu, thang hang) | "
                    "default_4 (cung chieu, hang L thang cot ngay duoi hang R, khong xien) | freeform. "
                    "Mac dinh: default_1, default_2, default_3, default_4",
    )
    type_machine: Optional[str] = Field(
        default="S",
        description="[OPTIONAL - mac dinh: S] Loai may: S (1 giuong kim) | D (2 giuong kim: co mui ten co duong ke DOUBLE). Mac dinh: S",
    )
    wales_per_inch: Optional[float] = Field(
        default=25.0,
        description="[OPTIONAL - mac dinh: 25] Cap kim ve (so o tren 1 inch), dung doi bien margin_inches ra so o. Mac dinh: 25",
    )
    courses_per_cm: float = Field(
        default=15.5, gt=0,
        description="[OPTIONAL - mac dinh: 15.5] So hang det tren 1 cm, dung doi chieu cao file P ra mm. Mac dinh: 15.5",
    )
    cos_per_pixel: float = Field(
        default=2.0, gt=0,
        description="[OPTIONAL - mac dinh: 2] So hang det tren 1 o, dung doi chieu cao file P ra mm. Mac dinh: 2",
    )
    margin_inches: float = Field(default=2.0, description="[OPTIONAL - mac dinh: 2] Bien toi thieu moi ben kho vai (inch). Mac dinh: 2")
    spacing_cells: int = Field(
        default=8, ge=0,
        description="[OPTIONAL - mac dinh: 8] Khoang cach giua vien ngoai cac chiec giay (o), dem theo hang va theo cot. "
                    "Chu thap nam ngoai vien giay chi can cach 3 o. Mac dinh: 8",
    )
    spacing_x_cells: Optional[int] = Field(
        default=None, ge=0,
        description="[OPTIONAL - mac dinh: = spacing_cells] Khoang cach giua vien giay theo hang ngang (trai / phai), don vi o. "
                    "Bo trong thi dung spacing_cells",
    )
    spacing_y_cells: Optional[int] = Field(
        default=None, ge=0,
        description="[OPTIONAL - mac dinh: = spacing_cells] Khoang cach giua vien giay theo cot doc (tren / duoi), don vi o. "
                    "Bo trong thi dung spacing_cells",
    )
    panel_number: int = Field(default=1, description="[OPTIONAL - mac dinh: 1] So kho tren thanh ma so lieu ben phai (1 | 2 | 3). Mac dinh: 1")
    count: int = Field(
        default=3, ge=1,
        description="[OPTIONAL - mac dinh: 3] So kho chia trong 3096 o: chieu rong file P = 3096 / count "
                    "(3 -> 1032, 2 -> 1548, 1 -> 3096, khac -> 3096 // count). Mac dinh: 3",
    )
    background_pattern: bool = Field(
        default=False,
        description="[OPTIONAL - mac dinh: true] Bat / tat luoi cham cam tren nen. "
                    "true: to cham cam theo chu ky pattern_x x pattern_y va gian cac chiec giay de diem danh dau trung cham cam. "
                    "false: nhu cu (nen tron, xep sat theo spacing, bo qua pattern_x / pattern_y). Mac dinh: true",
    )
    pattern_x: int = Field(
        default=2, ge=1,
        description="[OPTIONAL - mac dinh: 2] Chu ky X cua cham cam tren nen (so o theo hang ngang). "
                    "Goc la diem danh dau cua chiec giay dau tien (cot ngoai cung, hang duoi cung); "
                    "cac chiec sau duoc gian ra (khong bao gio gan hon spacing) de diem danh dau trung cham cam. Mac dinh: 2",
    )
    pattern_y: int = Field(
        default=3, ge=1,
        description="[OPTIONAL - mac dinh: 3] Chu ky Y cua cham cam tren nen (so o theo cot doc). "
                    "Chieu cao file P luon la boi so cua pattern_y. Mac dinh: 3",
    )
    remove_background: Optional[bool] = Field(
        default=None,
        description="[OPTIONAL - mac dinh: null = tu nhan dien] "
                    "null: tu nhan dien - anh KHONG co vien giay #AE14AE va KHONG co duong vien khep kin "
                    "-> coi la bang ve (khong xoa mau nao); con lai la ban ve giay (xoa nen). "
                    "true: luon coi la ban ve giay -> xoa mau nen (mau o mep anh / diem 0,0 va #91D2E2). "
                    "false: luon coi la bang ve (vd bang cac o vai mau) -> KHONG xoa mau nao, giu nguyen ca anh lam 1 mieng.",
    )

# Tong so o (kim) cua may, chia thanh `count` kho: 3 x 1032
FILE_P_TOTAL_WIDTH_CELLS = 3096

CREATE_FILE_P_V2_EXAMPLES = {
    "required_only": {
        "summary": "Chi field bat buoc (product_code, url_l, url_r)",
        "description": "Cac field con lai la OPTIONAL va dung gia tri mac dinh.",
        "value": {
            "product_code": "C95312QB",
            "url_l": "http://192.168.160.145:8000/files/xxx.png",
            "url_r": "http://192.168.160.145:8000/files/yyy.png",
        },
    },
    "full": {
        "summary": "Day du: field OPTIONAL dien san gia tri mac dinh",
        "description": (
            "BAT BUOC: product_code, url_l, url_r.\n\n"
            "OPTIONAL (mac dinh): layout_strategies = [default_1, default_2, default_3, default_4], "
            "type_machine = S, wales_per_inch = 25, margin_inches = 2, spacing_cells = 8, panel_number = 1,"
            "spacing_x_cells / spacing_y_cells = spacing_cells (khoang cach ngang / doc),"
            "count = 3 (chieu rong 3096 / count), "
            "background_pattern = true (bat luoi cham cam), "
            "pattern_x = 2, pattern_y = 3 (chu ky cham cam tren nen)."
        ),
        "value": {
            "product_code": "C95312QB",
            "url_l": "http://192.168.160.145:8000/files/xxx.png",
            "url_r": "http://192.168.160.145:8000/files/yyy.png",
            "layout_strategies": ["default_1", "default_2", "default_3", "default_4"],
            "type_machine": "S",
            "wales_per_inch": 25,
            "margin_inches": 2,
            "spacing_cells": 8,
            "spacing_x_cells": 8,
            "spacing_y_cells": 8,
            "panel_number": 1,
            "count": 3,
            "background_pattern": False,
            "pattern_x": 2,
            "pattern_y": 3,
            "remove_background": None,
        },
    },
}


@app.post("/api/v1/create_file_p_v2", tags=["PIXEL"])
@lock_by_product
def create_file_p_v2(req: CreateFilePV2Request = Body(openapi_examples=CREATE_FILE_P_V2_EXAMPLES)):
    """
    Xep hang file P tu file C (L/R): moi cach xep ra 1 file
    output_6/<product_code>_P_<strategy>.png gom giay, duong phan hang va 2 thanh ma so lieu.
    default_1: hang R / hang L, tat ca huong len. default_4: nhu default_1 nhung hang L thang cot ngay duoi hang R (khong xien).
    default_3: trong moi hang xen ke len / xuong, hang thang.
    default_2: nhu default_3 nhung cho phep so le. optimal: cach day nhat trong tat ca.
    best_strategy la cach xep duoc nhieu doi nhat tren moi o chieu dai vai.
    """
    print(req)
    code = (req.product_code or "").strip()
    unknown = [s for s in req.layout_strategies if s not in LAYOUT_STRATEGIES]
    if not code or not req.layout_strategies or unknown:
        return api_response("error",
                            message=f"product_code is required and layout_strategies must be in {list(LAYOUT_STRATEGIES)}",
                            http_code=422)
    if req.type_machine and req.type_machine.upper() not in ("S", "D"):
        return api_response("error", message="type_machine must be S or D", http_code=422)

    # product_code doubles as the code stamped into the strips, when every character has a glyph
    strip_code = code.upper()
    unsupported = unsupported_code_chars(strip_code)
    warnings = []
    if unsupported:
        strip_code = None
        warnings.append(f"product_code has characters without a glyph {unsupported}: the code strips are left empty.")

    try:
        path_l = download_image(req.url_l, f"{code}_create_p_v2_L")
        path_r = download_image(req.url_r, f"{code}_create_p_v2_R")
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)

    try:
        result = create_files_p_nesting(
            path_l, path_r, code, req.layout_strategies,
            output_dir="output_6",
            strip_code=strip_code,
            double_bed=(req.type_machine or "S").upper() == "D",
            wales_per_inch=req.wales_per_inch,
            courses_per_cm=req.courses_per_cm,
            cos_per_pixel=req.cos_per_pixel,
            panel_number=req.panel_number,
            margin_inches=req.margin_inches,
            spacing_cells=req.spacing_cells,
            spacing_x_cells=req.spacing_x_cells,
            spacing_y_cells=req.spacing_y_cells,
            canvas_width_cells=FILE_P_TOTAL_WIDTH_CELLS // req.count,
            background_pattern_enabled=req.background_pattern,
            background_pattern_period=(req.pattern_x, req.pattern_y),
            remove_background=req.remove_background,
        )
    except ValueError as e:
        return api_response("error", message=str(e), http_code=422)

    if not result["files"]:
        return api_response("error", data=result, message="No strategy could fit the pieces.", http_code=422)

    for r in result["results"]:
        if "error" not in r:
            r["warnings"] = warnings + r["warnings"]

    return api_response(
        "success",
        data={
            "product_code": req.product_code,
            "canvas_width_cells": FILE_P_TOTAL_WIDTH_CELLS // req.count,
            "files": result["files"],
            "canvas_sizes": [
                {
                    "layout_strategy": r["layout_strategy"],
                    "file": r["file"],
                    "width_cells": r["canvas_width_cells"],
                    "height_cells": r["canvas_height_cells"],
                    "width_mm": r["canvas_width_mm"],
                    "height_mm": r["canvas_height_mm"],
                }
                for r in result["results"] if "error" not in r
            ],
            "best_strategy": result["best_strategy"],
            # [L, R]: true = doc nhu bang ve (khong xoa nen), false = ban ve giay
            "is_board": result.get("is_board"),
            "results": result["results"],
            # "warnings": warnings,
        },
        message="Create file P v2 successfully.",
    )


class FinalizePRequest(BaseModel):
    product_code: str
    count: int                    # so luong kho vai (Number of fabric width)
    url_image: str                      # path (relative BASE_DIR) cua anh da chon
    type_machine: Optional[str] = None
    underlap: bool = False                # True: so thu tu 3 2 1, False: 1 2 3



@app.post("/api/v1/create_file_fc", tags=["PIXEL"])
@lock_by_product
def finalize_p(req: FinalizePRequest):

    path_image = download_image(req.url_image, f"{req.product_code}_create_fc")

    stem = (req.product_code or "").strip()
    image_abs = Path(path_image)
    fc_abs = f"output_6/{req.product_code}_FC.png"

    

    if req.type_machine == 'S':
        build_fc(count=req.count,
                main_path=str(image_abs),
                output_path=str(fc_abs),
                target_w=3120)
    if req.type_machine == 'D':
        build_fc(count=req.count,
                main_path=str(image_abs),
                output_path=str(fc_abs),
                target_w=3312)
    replace_number(image_path=str(fc_abs), count=req.count, underlap=req.underlap)
    if not req.underlap:
        flip_left_right(str(fc_abs))
    return api_response(
        "success",
        data={
            "files": [os.path.abspath(fc_abs)],
        },
        message="Finalize P successfully.",
    )

class AutoJobRequest(BaseModel):
    product_code: str                              # product code
    url_image: str                              # duong dan anh dang chinh, vd "/output_4/S.png"
    type_machine: Optional[str] = None      # "S" | "D" | None
    number_jackquard: Optional[int] = None # so luong jackquard (1 | 2 | None)

@app.post("/api/v1/auto_job", tags=["PIXEL"])
@lock_by_product
def auto_job(req: AutoJobRequest):

    image_path = download_image(req.url_image, f"{req.product_code}_auto_job")

    result_path = f"output_6/{req.product_code}_JC.png"
    if req.type_machine == "D":
        remap_colors_upscale_2d(image_path, str(result_path))
    if req.type_machine == "S":
        remap_colors_upscale(image_path, str(result_path))

    return api_response(
        "success",
        data={
            "files": [os.path.abspath(result_path)],
        },
        message="Auto job completed successfully.",
    )

class CombineFCRequest(BaseModel):
    product_code: str
    url_ff: str
    url_fb: str
    ff_rt: int = 0   # giá trị RT của FF: số pixel dịch hàng lẻ (> 0 phải, < 0 trái, 0 = không dịch)
    fb_rt: int = 0   # giá trị RT của FB: số pixel dịch hàng lẻ (> 0 phải, < 0 trái, 0 = không dịch)



@app.post("/api/v1/combine_fc", tags=["PIXEL"])
@lock_by_product
def combine_fc(req: CombineFCRequest):
    """
    Combine FF + FB into one image by interleaving columns (FF, FB, FF, FB, ...).

    If an RT value is given (ff_rt / fb_rt != 0), that image is first shifted by RT px
    in blocks of 8 rows: rows 1-4 shifted, rows 5-8 unchanged (c4_shift_rows).
    Image height must be divisible by 8. The input files are never modified.
    """
    ff_path = download_image(req.url_ff, f"{req.product_code}_combine_FF")
    fb_path = download_image(req.url_fb, f"{req.product_code}_combine_FB")
    missing = [p for p in (ff_path, fb_path) if not os.path.exists(p)]
    if missing:
        return api_response("error", message=f"File not found: {', '.join(missing)}",
                            http_code=404)

    out_dir = "output_6"
    os.makedirs(out_dir, exist_ok=True)

    # 1. có RT -> mỗi khối 8 hàng: dịch hàng 1-4 RT px, giữ nguyên hàng 5-8
    #    (lưu file mới, không sửa file gốc)
    try:
        if req.ff_rt:
            ff_path = shift_row_blocks(ff_path, req.ff_rt,
                                       os.path.join(out_dir, f"{req.product_code}_FF_shifted.png"))
        if req.fb_rt:
            fb_path = shift_row_blocks(fb_path, req.fb_rt,
                                       os.path.join(out_dir, f"{req.product_code}_FB_shifted.png"))
    except ValueError as e:
        return api_response("error", message=str(e), http_code=422)
    if ff_path is None or fb_path is None:
        return api_response("error", message="Cannot read FF/FB image", http_code=422)

    # 2. gộp [ff, fb]: cột chẵn lấy từ FF, cột lẻ lấy từ FB
    out_path = os.path.join(out_dir, f"{req.product_code}_combined_JC.png")
    interleave_columns(ff_path, fb_path, out_path)

    return api_response(
        "success",
        data={
            # "product_code": req.product_code,
            # "ff_path": os.path.abspath(ff_path),
            # "fb_path": os.path.abspath(fb_path),
            "files": [os.path.abspath(out_path)],
            # "result_path": os.path.abspath(out_path),
        },
        message="Combine FC successfully.",
    )


class ShiftRowsRequest(BaseModel):
    url_image: str     # đường dẫn ảnh đầu vào
    value: int          # số pixel dịch hàng lẻ: > 0 sang phải, < 0 sang trái




@app.post("/api/v1/shift_odd_rows", tags=["PIXEL"])
@lock_by_product
def shift_odd_rows_endpoint(req: ShiftRowsRequest):
    """
    Shift the odd rows (1, 3, 5, ...) of an image horizontally by `value` pixels.

    value > 0 -> right, value < 0 -> left. Pixels pushed past the edge wrap around
    to the other side. Even rows (0, 2, 4, ...) are unchanged. The input file is
    not modified; the result is saved to output_6/<name>_shifted_<hex>.png.
    """
    image_path = download_image(req.url_image,
                                f"{Path(urlparse(req.url_image).path).stem or rand_hex(6)}_shift")
    
    if not os.path.exists(image_path):
        return api_response("error", message=f"File not found: {image_path}",
                            http_code=404)

    out_dir = "output_6"
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_shifted_{rand_hex(6)}.png")

    result = shift_odd_rows(image_path, req.value, out_path)
    if result is None:
        return api_response("error", message=f"Cannot read image: {image_path}",
                            http_code=422)

    return api_response(
        "success",
        data={
            # "input_file": os.path.abspath(image_path),
            # "value": req.value,
            "files": [os.path.abspath(result)],
            # "output_path": os.path.abspath(result),
        },
        message="Shift odd rows successfully.",
    )

 
VALVE_CHAIN_FIELDS = (
    "course_per_pixel", "url_file_f", "barrenzahl", "barrentyp", "zul_max_kg",
    "max_versatzsprung", "max_ueberlegungssprung", "kg_pattern",
)


class CreateKmoRequest(BaseModel):
    name_machine: Optional[str] = None   # ten may det (RSJ_5_1 / RSJ_5_3 / HKS_3_1)
    gauge: Optional[int] = None          # Gauge (so nguyen)
    width: Optional[int] = None          # Width (so nguyen)
    rt: Optional[int] = None             # RT (so nguyen)
    product_code: Optional[str] = None   # ma hang (*)
    url_file_jc: Optional[str] = None      # duong dan anh da chon (relative BASE_DIR)
    kmo_has_valve_chain: Optional[bool] = False  # True if the KMO has a valve chain (van xich)

    # --- Chi bat buoc khi kmo_has_valve_chain = True (False -> bo qua) -------
    course_per_pixel: Optional[int] = None  # course per pixel (so nguyen)
    url_file_f: Optional[str] = None  # duong dan file F
    barrenzahl: Optional[int] = None  # so luong thanh chan (so nguyen)
    barrentyp: Optional[list[int]] = None  # loai thanh chan (do dai = barrenzahl)
    barre_aktiv: Optional[list[conint(ge=0, le=1)]] = None  # barreAktiv tung thanh (1 bat / 0 tat); None -> tat ca 1
    zul_max_kg: Optional[list[int]] = None  # max kg (do dai = barrenzahl)
    max_versatzsprung: Optional[list[int]] = None  # max versatzsprung (do dai = barrenzahl)
    max_ueberlegungssprung: Optional[list[int]] = None  # max ueberlegungssprung (do dai = barrenzahl)
    kg_pattern: Optional[list[list[list[int]]]] = None  # barrenzahl x n x [UL, UeL]

    model_config = {
        "json_schema_extra": {
            "example": {
                "name_machine": "RSJ_5_1",
                "gauge": 24,
                "width": 130,
                "rt": 1,
                "product_code": "C559034D",
                "url_file_jc": "http://host/files/JC.png",
                "kmo_has_valve_chain": True,
                "course_per_pixel": 1,
                "url_file_f": "http://host/files/F.png",
                "barrenzahl": 8,
                "barrentyp": [0, 0, 1, 1, 1, 1, 0, 0],
                "barre_aktiv": [1, 1, 1, 1, 1, 1, 1, 1],
                "zul_max_kg": [9, 9, 9, 9, 9, 9, 9, 9],
                "max_versatzsprung": [5, 5, 5, 5, 5, 5, 5, 5],
                "max_ueberlegungssprung": [1, 1, 1, 1, 1, 1, 1, 1],
                "kg_pattern": [
                    [[0, 1], [1, 1], [3, 2], [2, 2]],
                    [[3, 2], [2, 2], [0, 1], [1, 1]],
                    [[1, 0], [1, 1], [1, 2], [1, 1]],
                    [[1, 0], [1, 1], [1, 2], [1, 1]],
                    [[1, 1], [1, 0], [1, 1], [1, 2]],
                    [[1, 1], [1, 2], [1, 1], [1, 0]],
                    [[1, 1], [1, 0], [1, 1], [1, 2], [1, 1], [1, 0], [3, 3], [3, 4]],
                    [[3, 3], [3, 4], [3, 3], [3, 2], [3, 3], [3, 4], [1, 1], [1, 0]],
                ],
            }
        }
    }

    @model_validator(mode="after")
    def check_valve_chain(self):
        if not self.kmo_has_valve_chain:
            return self

        missing = [f for f in VALVE_CHAIN_FIELDS if getattr(self, f) in (None, "")]
        if missing:
            raise ValueError(
                "kmo_has_valve_chain = true -> bat buoc phai co: " + ", ".join(missing)
            )

        # cac list phai co dung barrenzahl phan tu
        n = self.barrenzahl
        wrong = [
            f"{f} ({len(getattr(self, f))})"
            for f in ("barrentyp", "barre_aktiv", "zul_max_kg", "max_versatzsprung",
                      "max_ueberlegungssprung", "kg_pattern")
            if getattr(self, f) is not None and len(getattr(self, f)) != n
        ]
        if wrong:
            raise ValueError(
                f"barrenzahl = {n} -> cac list phai co {n} phan tu, sai: " + ", ".join(wrong)
            )
        return self

def today_str():
    return datetime.now().strftime("%d.%m.%Y")


KMO_DIR = "KMO"


@app.post("/api/v1/create_kmo", tags=["PIXEL"])
@lock_by_product
def create_kmo(req: CreateKmoRequest):
    """Nhan thong so may tu tool Create KMO (trang /edit_image)."""
    print("=== create_kmo ===")
    print(f"Name machine : {req.name_machine}")
    print(f"Gauge        : {req.gauge}")
    print(f"Width        : {req.width}")
    print(f"RT           : {req.rt}")
    print(f"Product code : {req.product_code}")
    print(f"Image URL    : {req.url_file_jc}")
    print(f"KMO has valve chain: {req.kmo_has_valve_chain}")
    print(f"Course per pixel: {req.course_per_pixel}")
    print(f"File F URL   : {req.url_file_f}")
    # product_code dung lam ten thu muc xuat -> bat buoc phai co

    path_file_jc = download_image(req.url_file_jc, f"{req.product_code}_jc")

    code = (req.product_code or "").strip()

    
    to_1bit(path_file_jc, f"output_6/{code}_JC_1bit.png")
    w, h = Image.open(f"output_6/{code}_JC_1bit.png").size
    print(f"1-bit image size: {w} x {h}")
    output_dir = Path(KMO_DIR) / code          # KMO/<code>/: msr_jac.xml, msr_el.xml, <code>.kmo
    output_dir.mkdir(parents=True, exist_ok=True)

    day_time = today_str()
    create_jacquard_xml(
        image_path=f"output_6/{code}_JC_1bit.png",
        output_path=f"{output_dir}/msr_jac.xml",
        maschinen_name=req.name_machine,
        muster_name=code,
        feinheit=int(req.gauge),
        muster_datum=day_time,
        rt=int(req.rt),
        mc_breite_zoll=int(w/req.gauge),
        provided_on=day_time,
        provider=" / EAT-CM3-7803466",
        provider_software="EAT DesignScope Raschel  2024.24.64.91",
    )
    
    if req.kmo_has_valve_chain:
        list_zero_min = [0] * req.barrenzahl
        path_file_f = download_image(req.url_file_f, f"{req.product_code}_f")

        w_f, h_f = Image.open(path_file_f).size

        create_el_xml_2(f"{output_dir}/msr_el.xml", 
            muster_name=code,
            maschinen_name=req.name_machine, #x
            muster_datum=day_time,
            muster_laenge=h_f * int(req.course_per_pixel),
            feinheit=int(req.gauge), #x
            provided_on=day_time,
            provider=" / EAT-CM3-7803466",
            provider_software="EAT DesignScope Raschel  2024.24.64.91",
            mc_breite_zoll=int(w/req.gauge),
            breite=w, #x
            barrenzahl= req.barrenzahl,                       
            barrentyp=req.barrentyp,   
            barre_aktiv=req.barre_aktiv if req.barre_aktiv is not None else 1,
            zul_max_kg = req.zul_max_kg,
            zul_min_kg = list_zero_min,
            max_versatzsprung = req.max_versatzsprung,
            min_versatzsprung = list_zero_min,
            max_ueberlegungssprung = req.max_ueberlegungssprung,
            min_ueberlegungssprung = list_zero_min,
            laenge = h_f * int(req.course_per_pixel), 
            kg_pattern = req.kg_pattern
        )
    else:
        create_el_xml(f"{output_dir}/msr_el.xml", 
                    breite=w, 
                    muster_laenge=h, 
                    muster_name=code, 
                    maschinen_name=req.name_machine,
                    muster_datum=day_time, 
                    feinheit=int(req.gauge),
                    provided_on=day_time,
                    provider=" / EAT-CM3-7803466",
                    provider_software="EAT DesignScope Raschel  2024.24.64.91",
                    mc_breite_zoll=int(w/req.gauge)
        )
    # output_path,
    # breite=3120,
    # muster_laenge=1168,
    # muster_name="JC",
    # maschinen_name="RSJ_5_1",
    # muster_datum="10.09.2026",
    # feinheit="24",
    # provider="Finepro",
    # provided_on="10.09.2026",
    # provider_software="Finepro",
    # mc_breite_zoll="130",
    # memo="",
    # barrenzahl=0,

    # return 1

    # create_el_xml_2(f"{output_dir}/msr_el.xml", 
    #             muster_name=code,
    #             maschinen_name=req.name_machine, #x
    #             muster_datum=day_time,
    #             muster_laenge=2000,
    #             feinheit=int(req.gauge), #x
    #             provided_on=day_time,
    #             provider=" / EAT-CM3-7803466",
    #             provider_software="EAT DesignScope Raschel  2024.24.64.91",
    #             mc_breite_zoll=int(w/req.gauge),
    #             breite=w, #x
    #             barrenzahl=8,                           #x
    #             barrentyp=[0, 0, 1, 1, 1, 1, 0, 0],     #x
    #             zul_max_kg = [9, 9 , 9, 9, 9, 9, 9, 9],
    #             zul_min_kg = [0, 0 , 0, 0, 0, 0, 0, 0],
    #             max_versatzsprung = [5, 5, 5, 5, 5, 5, 5, 5],
    #             min_versatzsprung = [0, 0 , 0, 0, 0, 0, 0, 0],
    #             max_ueberlegungssprung = [1, 1 , 1, 1, 1, 1, 1, 1],
    #             min_ueberlegungssprung = [0, 0 , 0, 0, 0, 0, 0, 0],
    #             laenge=2000, 
    #             kg_pattern = [
    #                 [[0, 1], [1, 1], [3, 2], [2, 2]],
    #                 [[3, 2], [2, 2], [0, 1], [1, 1]],
    #                 [[1, 0], [1, 1], [1, 2], [1, 1]],
    #                 [[1, 0], [1, 1], [1, 2], [1, 1]],
    #                 [[1, 1], [1, 0], [1, 1], [1, 2]],
    #                 [[1, 1], [1, 2], [1, 1], [1, 0]],
    #                 [[1, 1], [1, 0], [1, 1], [1, 2], [1, 1], [1, 0], [3, 3], [3, 4]],
    #                 [[3, 3], [3, 4], [3, 3], [3, 2], [3, 3], [3, 4], [1, 1], [1, 0]],
    #             ])
    path_kmo = os.path.abspath(output_dir / f"{code}.kmo")
    folder_to_kmo(
        src_folder=str(output_dir),
        out_kmo=path_kmo,
    )

    return api_response(
        "success",
        data={
            # "product_code": req.product_code,
            # "kmo_file": path_kmo,
            # "output_dir": os.path.abspath(output_dir),
            "files": [path_kmo],
        },
        message="Create KMO successfully.",
    )

class EdgeColor(BaseModel):
    rgb: conlist(conint(ge=0, le=255), min_length=3, max_length=3)   # [r, g, b]


class EdgeBindingColors(BaseModel):
    T: EdgeColor     # mau T
    CD: EdgeColor    # mau CD
    BG: EdgeColor    # mau nen (background)

    model_config = {
        "json_schema_extra": {
            "example": {
                "T":  {"rgb": [255, 0, 0]},
                "CD": {"rgb": [0, 0, 255]},
                "BG": {"rgb": [255, 255, 255]},
            }
        }
    }


class EdgeBindingRequest(BaseModel):
    url_file: str                        # url anh (da rut gon con 3 mau)
    code_product: str                    # product code -> dat ten file output
    colors: EdgeBindingColors
    type: Optional[Literal["1001", "1012"]] = None   # None -> chay ca 2 kieu
    back: bool = False                   # True -> dung ham _back (doi mau theo hang xom NHIN BEN TRAI)


EDGE_BINDING_FUNCS = {
    "1001": baobien_10_01,
    "1012": baobien_10_12,
}

EDGE_BINDING_BACK_FUNCS = {
    "1001": baobien_10_01_back,
    "1012": baobien_10_12_back,
}


@app.post("/api/v1/edge_binding", tags=["PIXEL"])
@lock_by_product
def edge_binding(req: EdgeBindingRequest):
    code = (req.code_product or "").strip()
    print("=== edge_binding ===")
    print(f"Product code : {code}")
    print(f"File URL     : {req.url_file}")
    print(f"Type         : {req.type or 'all'}")
    print(f"Back         : {req.back}")

    if not code:
        return api_response("error", message="code_product is required.", http_code=400)

    rgbs = {role: tuple(getattr(req.colors, role).rgb) for role in ("T", "CD", "BG")}
    for role, rgb in rgbs.items():
        print(f"  {role:<2} : {rgb}")

    try:
        image_path = download_image(req.url_file, f"{code}_edge_binding")
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)

    funcs = EDGE_BINDING_BACK_FUNCS if req.back else EDGE_BINDING_FUNCS
    suffix = "_back" if req.back else ""
    types = [req.type] if req.type else list(funcs)
    files = []
    for t in types:
        output_path = f"output_6/{code}_EB_{t}{suffix}.png"
        funcs[t](
            T_SRC=rgbs["T"],
            CD_SRC=rgbs["CD"],
            BACKGROUND_SRC=rgbs["BG"],
            image_path=image_path,
            output_path=output_path,
            work_dir=f"output_6/tmp/{code}_EB_{t}{suffix}",
        )
        files.append(os.path.abspath(output_path))

    return api_response(
        "success",
        data={"files": files},
        message="Edge binding successfully.",
    )


class EdgeBindingRequest2(BaseModel):
    url_file: str                        # url anh (da rut gon con 3 mau)
    code_product: str                    # product code -> dat ten file output
    colors: EdgeBindingColors
    # Nguoi dung tu nhap, nhieu kieu cach nhau boi ';' hoac ',':
    #   "10-01" / "1001", "10-12" / "1012"  -> nhu edge_binding cu (co ho tro back)
    #   ma 8 so (vd "1110-1101")            -> moi ma 1 cach tao rieng, xem TYPE_RECIPES
    #                                          trong src/d12_baobien_types.py
    #   bo trong                             -> chay 1001 va 1012
    type: Optional[str] = Field(default=None,
                                examples=["10-01; 10-12", "1010-0112", "1110-1101", "1010-0101"])
    cos: Literal[1, 2] = Field(
        ...,
        description="[BAT BUOC] Cos cua image (so hang det tren 1 o): 1 hoac 2. "
                    "Chi xu ly image cos 1; cos 2 -> bao loi, yeu cau chuyen image ve cos 1.",
    )
    back: bool = False                   # chi ap dung cho 10-01 / 10-12


def _parse_edge_binding_types(raw: Optional[str]) -> list:
    """'10-01; 1110-1101' -> ['1001', '11101101']. Bao loi neu co kieu khong ho tro."""
    if not raw or not raw.strip():
        return list(EDGE_BINDING_FUNCS)
    types = []
    for part in raw.replace(",", ";").split(";"):
        t = part.replace("-", "").replace(" ", "")
        if not t:
            continue
        if t not in EDGE_BINDING_FUNCS and t not in TYPE_RECIPES:
            supported = ", ".join(["10-01", "10-12"] + [type_name(k) for k in TYPE_RECIPES])
            raise ValueError(f"type '{part.strip()}' khong ho tro (dung: {supported})")
        if t not in types:
            types.append(t)
    if not types:
        return list(EDGE_BINDING_FUNCS)
    return types


@app.post("/api/v1/edge_binding_2", tags=["PIXEL"])
@lock_by_product
def edge_binding_2(req: EdgeBindingRequest2):
    code = (req.code_product or "").strip()
    print("=== edge_binding_2 ===")
    print(f"Product code : {code}")
    print(f"File URL     : {req.url_file}")
    print(f"Type         : {req.type or 'all'}")
    print(f"Cos          : {req.cos}")
    print(f"Back         : {req.back}")

    if not code:
        return api_response("error", message="code_product is required.", http_code=400)
    if req.cos != 1:
        return api_response(
            "error",
            message=f"Image dang la cos {req.cos}. Vui long chuyen image ve cos 1 roi gui lai.",
            http_code=400,
        )
    try:
        types = _parse_edge_binding_types(req.type)
    except ValueError as e:
        return api_response("error", message=str(e), http_code=400)

    rgbs = {role: tuple(getattr(req.colors, role).rgb) for role in ("T", "CD", "BG")}
    for role, rgb in rgbs.items():
        print(f"  {role:<2} : {rgb}")

    try:
        image_path = download_image(req.url_file, f"{code}_edge_binding")
    except Exception as e:
        return api_response("error", message=f"Download failed: {e}", http_code=400)

    files = []
    for t in types:
        if t in TYPE_RECIPES:
            name = type_name(t)
            output_path = f"output_6/{code}_EB_{name}.png"
            work_dir = f"output_6/tmp/{code}_EB_{name}"
            single = f"{work_dir}/result_single.png"   # anh rong W (truoc khi ghep)
            baobien_by_type(t, T_SRC=rgbs["T"], CD_SRC=rgbs["CD"], BACKGROUND_SRC=rgbs["BG"],
                            image_path=image_path, output_path=single, work_dir=work_dir)
            # ma xxxx-xxxx: ghep cot chan/le (nguoc test_5) -> anh rong gap doi
            merge_even_odd_cols(single, single, output_path)
        else:
            funcs = EDGE_BINDING_BACK_FUNCS if req.back else EDGE_BINDING_FUNCS
            suffix = "_back" if req.back else ""
            output_path = f"output_6/{code}_EB_{t}{suffix}.png"
            funcs[t](
                T_SRC=rgbs["T"],
                CD_SRC=rgbs["CD"],
                BACKGROUND_SRC=rgbs["BG"],
                image_path=image_path,
                output_path=output_path,
                work_dir=f"output_6/tmp/{code}_EB_{t}{suffix}",
            )
        files.append(os.path.abspath(output_path))

    return api_response(
        "success",
        data={"files": files},
        message="Edge binding successfully.",
    )


CLEAN_DIRS = ["output", "output_6"]


class CleanOutputsRequest(BaseModel):
    dry_run: bool = False   # True -> chi liet ke file se xoa, khong xoa that


@app.post("/api/v1/clean_outputs", tags=["MAINTENANCE"])
def clean_outputs(req: CleanOutputsRequest = CleanOutputsRequest()):
    """Xoa moi FILE (tru .csv) ben trong output/ va output_6/, ke ca thu muc con.
    Giu nguyen tat ca thu muc (vd xoa output_6/downloads/2_split.pdf nhung giu output_6/downloads/).
    Rieng KMO/: xoa ca cac THU MUC con (KMO/<code>/ cung xml + .kmo), giu lai KMO/."""
    deleted, kept_csv, errors = [], [], []
    freed = 0
    for base in CLEAN_DIRS:
        if not os.path.isdir(base):
            continue
        for root, _dirs, names in os.walk(base):          # khong di vao symlink thu muc
            for name in names:
                path = os.path.join(root, name)
                if name.lower().endswith(".csv"):
                    kept_csv.append(path)
                    continue
                try:
                    size = os.lstat(path).st_size
                    if not req.dry_run:
                        os.remove(path)                    # symlink -> chi xoa link
                    deleted.append(path)
                    freed += size
                except OSError as e:                       # file dang bi dung / da bi xoa
                    errors.append({"file": path, "error": str(e)})

    # KMO/: xoa tung thu muc con KMO/<code>/
    deleted_kmo = []
    if os.path.isdir(KMO_DIR):
        for entry in os.scandir(KMO_DIR):
            if not entry.is_dir(follow_symlinks=False):
                continue
            try:
                size = sum(os.lstat(os.path.join(r, f)).st_size
                           for r, _d, fs in os.walk(entry.path) for f in fs)
                if not req.dry_run:
                    shutil.rmtree(entry.path)
                deleted_kmo.append(entry.path)
                freed += size
            except OSError as e:
                errors.append({"file": entry.path, "error": str(e)})

    print(f"=== clean_outputs (dry_run={req.dry_run}): "
          f"{len(deleted)} file, {len(deleted_kmo)} KMO folder, "
          f"{freed / 1024 / 1024:.1f} MB, giu {len(kept_csv)} csv ===")
    return api_response(
        "success" if not errors else "error",
        data={
            "dry_run": req.dry_run,
            "num_deleted": len(deleted),
            "freed_mb": round(freed / 1024 / 1024, 2),
            "num_kept_csv": len(kept_csv),
            "kept_csv": [os.path.abspath(p) for p in kept_csv],
            "errors": errors,
            # dry_run: tra ve danh sach day du de xem truoc; xoa that: chi 50 file dau
            "deleted_files": [os.path.abspath(p) for p in (deleted if req.dry_run else deleted[:50])],
            "num_deleted_kmo_folders": len(deleted_kmo),
            "deleted_kmo_folders": [os.path.abspath(p) for p in deleted_kmo],
        },
        message=(f"{'Would delete' if req.dry_run else 'Deleted'} {len(deleted)} files and "
                 f"{len(deleted_kmo)} KMO folders ({freed / 1024 / 1024:.1f} MB); "
                 f"kept {len(kept_csv)} csv files."),
    )


UPLOAD_DIR = "output_6/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
# phục vụ file đã upload tại /files/<tên file>
app.mount("/files", StaticFiles(directory=UPLOAD_DIR), name="files")




@app.post("/api/v1/upload_file", tags=["UPLOAD"])
def upload_file(request: Request, file: UploadFile = File(...)):
    """Upload 1 file, lưu vào output_6/uploads/, trả về url + path."""
    # tên ngẫu nhiên + giữ đuôi file -> không trùng, không bị path traversal
    ext = re.sub(r"[^a-z0-9.]", "", os.path.splitext(file.filename or "")[1].lower())
    name = f"{rand_hex(12)}{ext}"
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return api_response(
        "success",
        data={
            "filename": file.filename,
            "url": str(request.url_for("files", path=name)),
            "path": os.path.abspath(path),
        },
        message="Upload file successfully.",
    )


if __name__ == "__main__":
    import uvicorn
    # Production (nhieu nguoi dung):  python api.py
    #   -> API_WORKERS process chay song song (mac dinh 4), moi process co thread pool rieng.
    # Dev (tu reload khi sua code):   API_RELOAD=1 python api.py   (chi 1 process)
    port = int(os.environ.get("API_PORT", "8000"))
    if os.environ.get("API_RELOAD") == "1":
        uvicorn.run("api:app", host="0.0.0.0", port=port, reload=True)
    else:
        uvicorn.run("api:app", host="0.0.0.0", port=port,
                    workers=int(os.environ.get("API_WORKERS", "8")))