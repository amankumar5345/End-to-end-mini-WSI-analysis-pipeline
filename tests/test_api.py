"""API tests for the PathoLens server (real pipeline on the bundled sample slide)."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("starlette")
pytest.importorskip("sse_starlette")

from patholens.server import create_app
from patholens.settings import ROOT, Settings

from .asgi_client import ASGIClient
from .onnx_fixture import write_fixture_model

SMALL = "CMU-1-Small-Region.svs"


def _openslide_ok() -> bool:
    try:
        import openslide  # noqa: F401
    except (ImportError, OSError):
        return False
    return (ROOT / "app/sample_data" / SMALL).exists()


needs_slide = pytest.mark.skipif(not _openslide_ok(), reason="OpenSlide or sample slide missing")


def make_client(tmp_path: Path, **overrides) -> ASGIClient:
    settings = Settings(
        weights_dir=overrides.pop("weights_dir", tmp_path / "weights"),
        output_dir=tmp_path / "out",
        upload_dir=tmp_path / "uploads",
        sample_dirs=(ROOT / "app/sample_data",),
        **overrides,
    )
    return ASGIClient(create_app(settings))


@pytest.fixture
def client(tmp_path):
    c = make_client(tmp_path)
    yield c
    c.close()


def wait(client: ASGIClient, aid: str, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        snap = client.get(f"/api/analyses/{aid}").json()
        if snap["status"] in {"completed", "failed", "cancelled"}:
            return snap
        time.sleep(0.1)
    raise AssertionError("analysis did not finish")


def stages(snap: dict) -> dict:
    return {s["key"]: s for s in snap["stages"]}


def open_small(client: ASGIClient) -> dict:
    r = client.post(f"/api/samples/{SMALL}/open")
    assert r.status == 200, r.text
    return r.json()


# --- system -------------------------------------------------------------------------


def test_health_and_security_headers(client):
    r = client.get("/api/health")
    assert r.status == 200 and r.json()["status"] == "ok"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_system_reports_defaults(client):
    data = client.get("/api/system").json()
    assert data["pipeline_defaults"]["tile_size_px"] == 256
    assert data["pipeline_defaults"]["target_mpp"] == 0.5
    assert "svs" in data["supported_formats"]
    assert "not a medical device" in data["disclaimer"]


def test_results_keep_real_and_synthetic_apart(client):
    data = client.get("/api/results").json()
    assert data["camelyon16"]["provenance"] == "real"
    assert data["synthetic_smoke"]["provenance"] == "synthetic"
    assert data["edge"]["provenance"] == "synthetic"
    test = data["camelyon16"]["metrics"]["test"]
    assert test["auc"] == pytest.approx(0.8893, abs=1e-4)
    assert test["f1"] == pytest.approx(0.5943, abs=1e-4)
    assert "config" not in data["camelyon16"]["metrics"]


def test_unknown_analysis_is_friendly_404(client):
    r = client.get("/api/analyses/nope")
    assert r.status == 404
    err = r.json()["error"]
    assert err["title"] and err["hint"]
    assert "Traceback" not in r.text


# --- slides ---------------------------------------------------------------------------


@needs_slide
def test_samples_and_viewer_tiles(client):
    samples = {s["name"]: s for s in client.get("/api/samples").json()}
    assert samples[SMALL]["status"] == "bundled"
    assert samples["CMU-1.svs"]["status"] in {"remote", "local"}
    meta = open_small(client)
    assert (meta["width"], meta["height"]) == (2220, 2967)
    assert meta["mpp"] == pytest.approx(0.499)
    levels = meta["viewer"]["levels"]
    assert levels[0]["downsample"] == 1 and levels[-1]["width"] <= 512
    r = client.get(f"/api/slides/{meta['id']}/tiles/0/0/0.jpg")
    assert r.status == 200 and r.content[:2] == b"\xff\xd8"
    last = len(levels) - 1
    assert client.get(f"/api/slides/{meta['id']}/tiles/{last}/0/0.jpg").status == 200
    assert client.get(f"/api/slides/{meta['id']}/tiles/0/99/0.jpg").status == 404


def test_sample_not_downloaded_is_explained(client):
    r = client.post("/api/samples/CMU-2.svs/open")
    assert r.status == 404
    assert "download_samples.py" in r.json()["error"]["hint"]


def test_upload_rejects_bad_type_and_corrupt_slide(client):
    r = client.post("/api/slides/upload?filename=../../evil.exe", data=b"abc")
    assert r.status == 415
    r = client.post("/api/slides/upload?filename=broken.svs", data=b"not a slide")
    assert r.status == 422
    assert r.json()["error"]["code"] == "slide_unreadable"


def test_upload_filename_is_sanitized(client, tmp_path):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 250, np.uint8)).save(buf, format="PNG")
    r = client.post("/api/slides/upload?filename=..%2F..%2Fetc%2Fx.png", data=buf.getvalue())
    assert r.status == 201, r.text
    meta = r.json()
    assert meta["kind"] == "image" and meta["mpp_assumed"] is True
    stored = list((tmp_path / "uploads").iterdir())
    assert len(stored) == 1 and stored[0].parent == tmp_path / "uploads"
    assert ".." not in stored[0].name


# --- analyses ---------------------------------------------------------------------------


@needs_slide
def test_analysis_without_model_is_honest(client):
    meta = open_small(client)
    snap = client.post("/api/analyses", json_body={"slide_id": meta["id"], "max_tiles": 400})
    assert snap.status == 202
    final = wait(client, snap.json()["id"])
    st = stages(final)
    assert final["status"] == "completed"
    assert st["tissue"]["status"] == "completed"
    assert st["tissue"]["metrics"]["tissue_fraction"] == pytest.approx(0.3638, abs=1e-3)
    assert st["tiling"]["metrics"]["sampled"] == 33
    assert st["qc"]["metrics"]["passed"] == 32  # matches results/survey_summary.csv
    assert st["inference"]["status"] == "skipped"
    assert "never used as a substitute" in st["inference"]["message"]
    assert final["summary"]["patches_scored"] == 0
    tiles = client.get(f"/api/analyses/{final['id']}/tiles").json()["tiles"]
    assert len(tiles) == 33 and all(t["prob"] is None for t in tiles)


@needs_slide
def test_events_stream_is_real_and_ordered(client):
    meta = open_small(client)
    aid = client.post("/api/analyses", json_body={"slide_id": meta["id"]}).json()["id"]
    wait(client, aid)
    body = client.get(f"/api/analyses/{aid}/events").text
    assert "event: done" in body
    order = [
        line.split('"stage": "')[1].split('"')[0]
        for line in body.splitlines()
        if line.startswith("data:") and '"type": "stage"' in line and '"running"' in line
    ]
    assert order[:5] == ["input", "read", "tissue", "tiling", "qc"]


@needs_slide
def test_patch_cap_is_reported(client):
    meta = open_small(client)
    aid = client.post("/api/analyses", json_body={"slide_id": meta["id"], "max_tiles": 10}).json()[
        "id"
    ]
    final = wait(client, aid)
    assert final["tiling"]["available"] == 33
    assert final["tiling"]["sampled"] == 10
    assert final["tiling"]["capped"] is True
    assert any("not analysed" in n for n in final["notices"])


@needs_slide
def test_fixture_model_is_never_auto_selected(tmp_path):
    write_fixture_model(tmp_path / "weights", provenance="synthetic_smoke")
    c = make_client(tmp_path)
    try:
        models = c.get("/api/models").json()
        assert models["models"][0]["available"] is True
        assert models["models"][0]["is_synthetic"] is True
        assert models["default"] is None
        meta = open_small(c)
        aid = c.post("/api/analyses", json_body={"slide_id": meta["id"]}).json()["id"]
        assert stages(wait(c, aid))["inference"]["status"] == "skipped"
    finally:
        c.close()


@needs_slide
def test_inference_path_with_explicit_fixture_model(tmp_path):
    write_fixture_model(tmp_path / "weights", provenance="test_fixture")
    c = make_client(tmp_path)
    try:
        meta = open_small(c)
        aid = c.post(
            "/api/analyses",
            json_body={"slide_id": meta["id"], "model_key": "fp32", "stain_method": "macenko"},
        ).json()["id"]
        final = wait(c, aid)
        st = stages(final)
        assert final["status"] == "completed", final["error"]
        assert st["inference"]["metrics"]["scored"] == 32
        assert st["stain"]["status"] == "completed"
        assert final["model"]["threshold"] == 0.5
        assert "default" in final["model"]["threshold_source"]
        probs = [t["prob"] for t in c.get(f"/api/analyses/{aid}/tiles").json()["tiles"]]
        scored = [p for p in probs if p is not None]
        assert len(scored) == 32 and all(0.0 <= p <= 1.0 for p in scored)
        assert c.get(f"/api/analyses/{aid}/images/heatmap.png").status == 200
        csv_text = c.get(f"/api/analyses/{aid}/export/patches.csv").text
        assert csv_text.splitlines()[0].startswith("tile_id,")
    finally:
        c.close()


def test_real_provenance_uses_validation_threshold(tmp_path):
    write_fixture_model(tmp_path / "weights", provenance="camelyon16")
    c = make_client(tmp_path)
    try:
        m = c.get("/api/models").json()
        assert m["default"] == "fp32"
        assert m["models"][0]["threshold"] == pytest.approx(0.505, abs=1e-3)
        assert "validation" in m["models"][0]["threshold_source"]
    finally:
        c.close()


def test_checksum_mismatch_disables_model(tmp_path):
    import json

    path = write_fixture_model(tmp_path / "weights", provenance="camelyon16")
    meta = json.loads(path.with_suffix(".json").read_text())
    meta["sha256"] = "0" * 64
    path.with_suffix(".json").write_text(json.dumps(meta))
    c = make_client(tmp_path)
    try:
        model = c.get("/api/models").json()["models"][0]
        assert model["available"] is False and "SHA-256" in model["reason"]
    finally:
        c.close()


@needs_slide
def test_duplicate_runs_blocked_and_cancel_works(client):
    meta = open_small(client)
    gate = threading.Event()
    # Occupy the single worker so the next run stays queued deterministically.
    svc = client._run(_services(client))
    svc.analyses._executor.submit(gate.wait)
    aid = client.post("/api/analyses", json_body={"slide_id": meta["id"]}).json()["id"]
    dup = client.post("/api/analyses", json_body={"slide_id": meta["id"]})
    assert dup.status == 409 and dup.json()["error"]["code"] == "analysis_in_progress"
    assert client.post(f"/api/analyses/{aid}/cancel").status == 200
    gate.set()
    final = wait(client, aid)
    assert final["status"] == "cancelled"
    assert all(s["status"] == "skipped" for s in final["stages"])


async def _services(client):
    return client.app.state.services


@needs_slide
def test_qc_exploration_does_not_change_run(client):
    meta = open_small(client)
    aid = client.post("/api/analyses", json_body={"slide_id": meta["id"]}).json()["id"]
    wait(client, aid)
    strict = client.post(f"/api/analyses/{aid}/qc/explore", json_body={"lap_var_min": 1e9}).json()
    assert strict["pass_count"] == 0
    assert strict["reason_counts"]["blur_laplacian"] == 33
    assert stages(client.get(f"/api/analyses/{aid}").json())["qc"]["metrics"]["passed"] == 32
    bad = client.post(f"/api/analyses/{aid}/qc/explore", json_body={"max_ink_fraction": 7})
    assert bad.status == 422


@needs_slide
def test_stain_lab_panels(client):
    meta = open_small(client)
    aid = client.post("/api/analyses", json_body={"slide_id": meta["id"]}).json()["id"]
    wait(client, aid)
    data = client.get(f"/api/analyses/{aid}/stain/0").json()
    assert set(data["panels"]) == {"original", "reinhard", "macenko"}
    for p in data["panels"].values():
        assert p["image"].startswith("data:image/png;base64,")
        assert set(p["stats"]) == {"L", "a", "b"}


def test_blank_image_reports_no_tissue(client):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((600, 600, 3), 255, np.uint8)).save(buf, format="PNG")
    meta = client.post("/api/slides/upload?filename=blank.png", data=buf.getvalue()).json()
    aid = client.post("/api/analyses", json_body={"slide_id": meta["id"]}).json()["id"]
    final = wait(client, aid)
    st = stages(final)
    assert final["status"] == "completed"
    assert st["tissue"]["metrics"]["tissue_fraction"] == 0
    assert st["tiling"]["metrics"]["sampled"] == 0
    assert st["qc"]["status"] == "skipped"
    assert any("No tissue" in n for n in final["notices"])
