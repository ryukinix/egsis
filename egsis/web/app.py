import base64
import json
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from egsis.web import service
from egsis.web.schemas import (
    SampleInfo,
    SegmentationParams,
    SegmentResponse,
    SuperpixelParams,
    SuperpixelsResponse,
)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="EGSIS Web",
    description="Interactive Graph-based Semi-Supervised Image Segmentation",
    version="0.1.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_path))


@app.get("/api/samples", response_model=List[SampleInfo])
def get_samples() -> List[SampleInfo]:
    return service.list_samples()


@app.get("/api/samples/{sample_id}")
def get_sample_image(sample_id: str) -> Response:
    try:
        png_bytes = service.get_sample_png(sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=png_bytes, media_type="image/png")


@app.post("/api/superpixels", response_model=SuperpixelsResponse)
async def compute_superpixels(
    image: UploadFile = File(...),
    params: str = Form("{}"),
) -> SuperpixelsResponse:
    try:
        parsed = SuperpixelParams(**json.loads(params))
        raw = await image.read()
        img = service.decode_rgb_image(raw)
        segments, overlay_bytes, elapsed_ms = service.run_superpixels(img, parsed)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SuperpixelsResponse(
        width=int(img.shape[1]),
        height=int(img.shape[0]),
        n_superpixels=int(len(set(segments.ravel().tolist()))),
        elapsed_ms=round(elapsed_ms, 2),
        superpixels_png_b64=base64.b64encode(overlay_bytes).decode("ascii"),
    )


@app.post("/api/segment", response_model=SegmentResponse)
async def segment_image(
    image: UploadFile = File(...),
    labels: UploadFile = File(...),
    params: str = Form("{}"),
) -> SegmentResponse:
    try:
        parsed = SegmentationParams(**json.loads(params))
        img_raw = await image.read()
        lbl_raw = await labels.read()
        img = service.decode_rgb_image(img_raw)
        lbl = service.decode_label_mask(lbl_raw, (img.shape[0], img.shape[1]))
        mask, segments, classes, overlay_bytes, elapsed_ms, particle_walk = (
            service.run_segmentation(img, lbl, parsed)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SegmentResponse(
        width=int(img.shape[1]),
        height=int(img.shape[0]),
        n_superpixels=int(len(set(segments.ravel().tolist()))),
        classes=classes,
        elapsed_ms=round(elapsed_ms, 2),
        mask_png_b64=service.encode_gray_png_b64(mask),
        superpixels_png_b64=base64.b64encode(overlay_bytes).decode("ascii"),
        particle_walk=particle_walk,
    )


@app.post("/api/export")
async def export_cutout(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    selected_classes: str = Form("[2]"),
) -> Response:
    try:
        classes = [int(c) for c in json.loads(selected_classes)]
        img_raw = await image.read()
        mask_raw = await mask.read()
        img = service.decode_rgb_image(img_raw)
        mask_arr = service.decode_label_mask(mask_raw, (img.shape[0], img.shape[1]))
        png_bytes = service.export_transparent_png(img, mask_arr, classes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="egsis_cutout.png"'},
    )
