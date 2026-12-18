import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from egsis.web.app import app  # noqa: E402


@pytest.fixture
def client():
    return TestClient(app)


def _make_synthetic_image_bytes(w=64, h=64) -> bytes:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = 30
    arr[:, :, 2] = 180
    # Bright green square object in the center
    arr[16:48, 16:48, 0] = 40
    arr[16:48, 16:48, 1] = 220
    arr[16:48, 16:48, 2] = 40
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_label_bytes(w=64, h=64, single_class=False) -> bytes:
    lbl = np.zeros((h, w), dtype=np.uint8)
    lbl[2:10, 2:10] = 1
    if not single_class:
        lbl[24:40, 24:40] = 2
    buf = io.BytesIO()
    Image.fromarray(lbl, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_index_returns_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "EGSIS" in res.text


def test_samples_list_and_fetch(client):
    res = client.get("/api/samples")
    assert res.status_code == 200
    samples = res.json()
    assert len(samples) >= 3
    first_id = samples[0]["id"]
    img_res = client.get(f"/api/samples/{first_id}")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/png"
    im = Image.open(io.BytesIO(img_res.content))
    assert im.size == (samples[0]["width"], samples[0]["height"])


def test_sample_not_found(client):
    res = client.get("/api/samples/nonexistent_sample_xyz")
    assert res.status_code == 404


def test_superpixels_endpoint(client):
    img_bytes = _make_synthetic_image_bytes()
    params = {"superpixel_segments": 30, "superpixel_compactness": 15, "superpixel_sigma": 0.5}
    res = client.post(
        "/api/superpixels",
        files={"image": ("test.png", img_bytes, "image/png")},
        data={"params": json.dumps(params)},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["width"] == 64
    assert body["height"] == 64
    assert body["n_superpixels"] > 0
    overlay = Image.open(io.BytesIO(base64.b64decode(body["superpixels_png_b64"])))
    assert overlay.mode == "RGBA"
    assert overlay.size == (64, 64)


def test_segment_requires_at_least_two_classes(client):
    img_bytes = _make_synthetic_image_bytes()
    lbl_bytes = _make_label_bytes(single_class=True)
    res = client.post(
        "/api/segment",
        files={
            "image": ("test.png", img_bytes, "image/png"),
            "labels": ("labels.png", lbl_bytes, "image/png"),
        },
        data={"params": json.dumps({"superpixel_segments": 30, "lcu_max_iter": 20})},
    )
    assert res.status_code == 400


def test_segment_and_export_transparent_png(client):
    img_bytes = _make_synthetic_image_bytes()
    lbl_bytes = _make_label_bytes(single_class=False)
    params = {
        "superpixel_segments": 30,
        "superpixel_compactness": 15,
        "superpixel_sigma": 0.5,
        "feature_extraction": "cielab_grad",
        "feature_similarity": "adaptive_rbf",
        "lcu_max_iter": 30,
        "lcu_weighted_degree": True,
        "lcu_weighted_vote": True,
    }
    seg_res = client.post(
        "/api/segment",
        files={
            "image": ("test.png", img_bytes, "image/png"),
            "labels": ("labels.png", lbl_bytes, "image/png"),
        },
        data={"params": json.dumps(params)},
    )
    assert seg_res.status_code == 200
    body = seg_res.json()
    assert body["classes"] == [1, 2]
    mask_raw = base64.b64decode(body["mask_png_b64"])
    mask_arr = np.array(Image.open(io.BytesIO(mask_raw)))
    assert set(np.unique(mask_arr).tolist()) == {1, 2}

    exp_res = client.post(
        "/api/export",
        files={
            "image": ("test.png", img_bytes, "image/png"),
            "mask": ("mask.png", mask_raw, "image/png"),
        },
        data={"selected_classes": json.dumps([2])},
    )
    assert exp_res.status_code == 200
    assert exp_res.headers["content-type"] == "image/png"
    rgba = np.array(Image.open(io.BytesIO(exp_res.content)))
    assert rgba.shape == (64, 64, 4)
    # Pixels in class 2 have alpha == 255; pixels in class 1 have alpha == 0
    assert np.all(rgba[mask_arr == 2, 3] == 255)
    assert np.all(rgba[mask_arr == 1, 3] == 0)


def test_segment_with_particle_walk_history(client):
    img_bytes = _make_synthetic_image_bytes()
    lbl_bytes = _make_label_bytes(single_class=False)
    params = {
        "superpixel_segments": 30,
        "superpixel_compactness": 15,
        "superpixel_sigma": 0.5,
        "lcu_max_iter": 20,
        "record_history": True,
        "max_history_frames": 15,
    }
    res = client.post(
        "/api/segment",
        files={
            "image": ("test.png", img_bytes, "image/png"),
            "labels": ("labels.png", lbl_bytes, "image/png"),
        },
        data={"params": json.dumps(params)},
    )
    assert res.status_code == 200
    body = res.json()
    pw = body["particle_walk"]
    assert pw is not None
    assert pw["max_iter"] == 20
    assert len(pw["centroids"]) == body["n_superpixels"]
    assert len(pw["edges"]) > 0
    assert len(pw["frames"]) >= 2
    assert pw["frames"][0]["iteration"] == 0
    assert pw["frames"][-1]["iteration"] == 20
    assert len(pw["frames"][0]["node_class"]) == body["n_superpixels"]
    assert len(pw["frames"][0]["node_energy"]) == body["n_superpixels"]
    # Later frames must contain directed particle flows across superpixels
    assert any(len(f["flows"]) > 0 for f in pw["frames"][1:])
    seg_img = Image.open(io.BytesIO(base64.b64decode(pw["segments_png_b64"])))
    assert seg_img.mode == "RGB"
    assert seg_img.size == (64, 64)
