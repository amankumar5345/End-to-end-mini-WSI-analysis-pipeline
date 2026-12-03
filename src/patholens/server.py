"""Starlette application: JSON API under /api plus the built web frontend.

Run with ``python -m patholens`` (see ``__main__.py``).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import platform
from typing import Any

from pydantic import ValidationError
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from patholens import DISCLAIMER, __version__
from patholens.analysis import AnalysisManager, AnalysisRequest, ThresholdParams
from patholens.errors import AppError
from patholens.models import ModelRegistry
from patholens.results import load_results, survey_by_slide
from patholens.settings import Settings, get_settings
from patholens.slides import ALLOWED_SUFFIXES, SlideRegistry, encode_jpeg
from patholens.stainlab import compare

log = logging.getLogger("patholens")


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.slides = SlideRegistry(settings)
        self.models = ModelRegistry(settings)
        self.analyses = AnalysisManager(settings, self.models)


def _svc(request: Request) -> Services:
    return request.app.state.services


def _json(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(json.loads(json.dumps(data, default=_default)), status_code=status)


def _default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.generic):
        v = o.item()
        return None if isinstance(v, float) and not np.isfinite(v) else v
    return str(o)


async def _body(request: Request, model):
    try:
        data = await request.json()
    except ValueError as exc:
        raise AppError("invalid_json", "Invalid request", "Body is not valid JSON.") from exc
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        raise AppError(
            "invalid_parameters",
            "Invalid parameters",
            f"{where}: {first.get('msg')}",
            "Check the highlighted setting and try again.",
            status=422,
        ) from exc


def _int(request: Request, name: str, default: int, lo: int, hi: int) -> int:
    raw = request.query_params.get(name)
    if raw is None:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError as exc:
        raise AppError(
            "invalid_parameters", "Invalid parameter", f"{name} must be an integer"
        ) from exc


# --- system ----------------------------------------------------------------------------


async def health(request: Request) -> Response:
    return _json({"status": "ok", "version": __version__})


async def system(request: Request) -> Response:
    svc = _svc(request)
    info: dict[str, Any] = {
        "version": __version__,
        "engine": "wsipipe",
        "disclaimer": DISCLAIMER,
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "cpu_count": os.cpu_count(),
        "supported_formats": sorted(s.lstrip(".") for s in ALLOWED_SUFFIXES),
        "max_upload_mb": svc.settings.max_upload_mb,
        "max_tiles_default": svc.settings.max_tiles_default,
        "max_tiles_limit": svc.settings.max_tiles_limit,
        "web_built": (svc.settings.web_dist / "index.html").exists(),
    }
    try:
        import openslide

        info["openslide"] = {
            "available": True,
            "version": getattr(openslide, "__library_version__", None),
            "python": getattr(openslide, "__version__", None),
        }
    except (ImportError, OSError) as exc:
        info["openslide"] = {"available": False, "error": str(exc)}
    try:
        import onnxruntime as ort

        info["onnxruntime"] = {
            "available": True,
            "version": ort.__version__,
            "providers": ort.get_available_providers(),
        }
    except ImportError as exc:
        info["onnxruntime"] = {"available": False, "error": str(exc)}
    cfg = svc.analyses.base_config
    info["pipeline_defaults"] = {
        "target_mpp": cfg.io.target_mpp,
        "tile_size_px": cfg.tiling.tile_size_px,
        "tissue_threshold": cfg.tiling.tissue_threshold,
        "stain_method": cfg.stain.method,
        "qc_thresholds": cfg.qc.thresholds.__dict__,
        "tissue": cfg.tissue.__dict__,
        "seed": cfg.seed,
    }
    return _json(info)


# --- samples & slides ------------------------------------------------------------------


async def samples(request: Request) -> Response:
    svc = _svc(request)
    return _json(svc.slides.samples(survey_by_slide(svc.settings)))


async def open_sample(request: Request) -> Response:
    svc = _svc(request)
    slide = await run_in_threadpool(svc.slides.open_sample, request.path_params["name"])
    return _json(await run_in_threadpool(slide.metadata))


async def upload(request: Request) -> Response:
    svc = _svc(request)
    filename = request.query_params.get("filename") or request.headers.get("x-filename", "")
    if not filename:
        raise AppError("missing_filename", "Missing file name", "Send ?filename=<name>.")
    length = request.headers.get("content-length")
    if length and int(length) > svc.settings.max_upload_mb * 2**20:
        raise AppError(
            "upload_too_large",
            "File too large",
            f"Uploads are limited to {svc.settings.max_upload_mb} MB.",
            status=413,
        )
    slide = await svc.slides.save_upload(filename, request.stream())
    return _json(await run_in_threadpool(slide.metadata), status=201)


async def list_slides(request: Request) -> Response:
    svc = _svc(request)
    return _json([await run_in_threadpool(s.metadata) for s in svc.slides.list()])


async def slide_detail(request: Request) -> Response:
    slide = _svc(request).slides.get(request.path_params["sid"])
    return _json(await run_in_threadpool(slide.metadata))


async def slide_delete(request: Request) -> Response:
    svc = _svc(request)
    sid = request.path_params["sid"]
    for run in svc.analyses.list():
        if run.slide.id == sid and run.status in {"queued", "running"}:
            raise AppError(
                "slide_busy",
                "Slide in use",
                "An analysis is running on this slide.",
                "Cancel it first.",
                status=409,
            )
    await run_in_threadpool(svc.slides.remove, sid)
    return _json({"removed": sid})


_IMG_CACHE = {"Cache-Control": "private, max-age=3600"}


async def slide_thumbnail(request: Request) -> Response:
    slide = _svc(request).slides.get(request.path_params["sid"])
    size = _int(request, "max", 1024, 64, 2048)
    rgb = await run_in_threadpool(slide.thumbnail, size)
    return Response(encode_jpeg(rgb), media_type="image/jpeg", headers=_IMG_CACHE)


async def slide_tile(request: Request) -> Response:
    slide = _svc(request).slides.get(request.path_params["sid"])
    p = request.path_params
    data = await run_in_threadpool(slide.viewer_tile, int(p["k"]), int(p["tx"]), int(p["ty"]))
    return Response(data, media_type="image/jpeg", headers=_IMG_CACHE)


# --- models & results ------------------------------------------------------------------


async def models(request: Request) -> Response:
    svc = _svc(request)
    items = await run_in_threadpool(svc.models.list)
    return _json(
        {
            "models": items,
            "default": svc.models.default_key(),
            "weights_dir": str(svc.settings.weights_dir.name),
        }
    )


async def results(request: Request) -> Response:
    return _json(await run_in_threadpool(load_results, _svc(request).settings))


async def recent(request: Request) -> Response:
    svc = _svc(request)
    live = [r.snapshot() for r in sorted(svc.analyses.list(), key=lambda r: -r.created)]
    return _json({"live": live, "saved": svc.analyses.recent_saved()})


# --- analyses ----------------------------------------------------------------------------


async def create_analysis(request: Request) -> Response:
    svc = _svc(request)
    req = await _body(request, AnalysisRequest)
    slide = svc.slides.get(req.slide_id)
    run = svc.analyses.start(slide, req)
    return _json(run.snapshot(), status=202)


async def analysis_detail(request: Request) -> Response:
    return _json(_svc(request).analyses.get(request.path_params["aid"]).snapshot())


async def analysis_cancel(request: Request) -> Response:
    return _json(_svc(request).analyses.cancel(request.path_params["aid"]).snapshot())


async def analysis_events(request: Request) -> Response:
    run = _svc(request).analyses.get(request.path_params["aid"])
    after = _int(request, "after", -1, -1, 10**9)

    async def stream():
        sent = after
        while True:
            if await request.is_disconnected():
                return
            with run.lock:
                pending = [e for e in run.events if e["seq"] > sent]
            for ev in pending:
                sent = ev["seq"]
                yield {
                    "event": ev["type"],
                    "id": str(ev["seq"]),
                    "data": json.dumps(ev, default=_default),
                }
                if ev["type"] == "done":
                    return
            await asyncio.sleep(0.2)

    return EventSourceResponse(stream(), ping=15)


async def analysis_tiles(request: Request) -> Response:
    svc = _svc(request)
    run = svc.analyses.get(request.path_params["aid"])
    return _json({"tiles": svc.analyses.tiles_json(run), "tiling": run.tiling})


def _tile_row(run, index: int):
    if run.tiles.empty or index < 0 or index >= len(run.tiles):
        raise AppError("tile_not_found", "Patch not found", f"No patch #{index}.", status=404)
    return run.tiles.iloc[index]


async def analysis_tile_image(request: Request) -> Response:
    from wsipipe.tiling.geometry import read_tile

    run = _svc(request).analyses.get(request.path_params["aid"])
    row = _tile_row(run, int(request.path_params["index"]))

    def work() -> bytes:
        slide = run.slide
        with slide._lock:
            rgb = read_tile(slide.reader(), row)
        return encode_jpeg(rgb, 90)

    data = await run_in_threadpool(work)
    return Response(data, media_type="image/jpeg", headers=_IMG_CACHE)


async def analysis_image(request: Request) -> Response:
    run = _svc(request).analyses.get(request.path_params["aid"])
    name = request.path_params["name"]
    data = run.heatmap_png if name == "heatmap" else run.images.get(name)
    if data is None:
        raise AppError(
            "image_not_ready", "Image not available", f"'{name}' was not produced.", status=404
        )
    return Response(data, media_type="image/png", headers=_IMG_CACHE)


async def analysis_qc_explore(request: Request) -> Response:
    svc = _svc(request)
    run = svc.analyses.get(request.path_params["aid"])
    params = await _body(request, ThresholdParams)
    return _json(await run_in_threadpool(svc.analyses.explore_qc, run, params))


async def analysis_stain(request: Request) -> Response:
    from wsipipe.tiling.geometry import read_tile

    svc = _svc(request)
    run = svc.analyses.get(request.path_params["aid"])
    row = _tile_row(run, int(request.path_params["index"]))
    ref = svc.settings.root / (run.config.stain.reference or "assets/stain_reference.png")
    if not ref.exists():
        raise AppError(
            "stain_reference_missing",
            "Stain reference missing",
            "assets/stain_reference.png was not found.",
        )

    def work():
        with run.slide._lock:
            rgb = read_tile(run.slide.reader(), row)
        return compare(rgb, ref, seed=run.config.seed)

    return _json(await run_in_threadpool(work))


async def export_tiles(request: Request) -> Response:
    run = _svc(request).analyses.get(request.path_params["aid"])
    buf = io.StringIO()
    run.tiles.to_csv(buf, index=False)
    name = f"patholens_{run.slide.path.stem}_{run.id}_patches.csv"
    return Response(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


async def export_summary(request: Request) -> Response:
    run = _svc(request).analyses.get(request.path_params["aid"])
    body = json.dumps({**run.snapshot(), "disclaimer": DISCLAIMER}, indent=2, default=_default)
    name = f"patholens_{run.slide.path.stem}_{run.id}_summary.json"
    return Response(
        body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


# --- app ---------------------------------------------------------------------------------


async def app_error(request: Request, exc: AppError) -> Response:
    if exc.status >= 500:
        log.warning("%s %s -> %s: %s", request.method, request.url.path, exc.code, exc.detail)
    return JSONResponse(exc.to_dict(), status_code=exc.status)


async def unhandled(request: Request, exc: Exception) -> Response:
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        {
            "error": {
                "code": "internal_error",
                "title": "Something went wrong",
                "detail": "The server hit an unexpected error. Details are in the server log.",
                "hint": "Retry the action. If it keeps failing, restart the server.",
                "retryable": True,
            }
        },
        status_code=500,
    )


class SecurityHeaders:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                headers += [
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-frame-options", b"DENY"),
                    (
                        b"content-security-policy",
                        b"default-src 'self'; img-src 'self' data: blob:; style-src 'self' "
                        b"'unsafe-inline'; script-src 'self'; connect-src 'self'; "
                        b"frame-ancestors 'none'",
                    ),
                ]
            await send(message)

        await self.app(scope, receive, send_wrapper)


def _frontend(settings: Settings):
    if (settings.web_dist / "index.html").exists():
        return StaticFiles(directory=str(settings.web_dist), html=True)

    async def missing(scope, receive, send):
        html = (
            "<!doctype html><meta charset=utf-8><title>PathoLens API</title>"
            "<body style='font-family:system-ui;max-width:42rem;margin:4rem auto;line-height:1.5'>"
            "<h1>PathoLens API is running</h1><p>The web frontend has not been built yet. "
            "Run <code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code> and reload. "
            "The JSON API is available under <a href='/api/system'>/api/system</a>.</p></body>"
        )
        await HTMLResponse(html, status_code=503)(scope, receive, send)

    return missing


def create_app(settings: Settings | None = None) -> Starlette:
    settings = settings or get_settings()
    A = "/api/analyses/{aid}"
    routes = [
        Route("/api/health", health),
        Route("/api/system", system),
        Route("/api/samples", samples),
        Route("/api/samples/{name}/open", open_sample, methods=["POST"]),
        Route("/api/slides", list_slides),
        Route("/api/slides/upload", upload, methods=["POST"]),
        Route("/api/slides/{sid}", slide_detail),
        Route("/api/slides/{sid}", slide_delete, methods=["DELETE"]),
        Route("/api/slides/{sid}/thumbnail.jpg", slide_thumbnail),
        Route("/api/slides/{sid}/tiles/{k:int}/{tx:int}/{ty:int}.jpg", slide_tile),
        Route("/api/models", models),
        Route("/api/results", results),
        Route("/api/recent", recent),
        Route("/api/analyses", create_analysis, methods=["POST"]),
        Route(A, analysis_detail),
        Route(A + "/cancel", analysis_cancel, methods=["POST"]),
        Route(A + "/events", analysis_events),
        Route(A + "/tiles", analysis_tiles),
        Route(A + "/tiles/{index:int}.jpg", analysis_tile_image),
        Route(A + "/images/{name}.png", analysis_image),
        Route(A + "/qc/explore", analysis_qc_explore, methods=["POST"]),
        Route(A + "/stain/{index:int}", analysis_stain),
        Route(A + "/export/patches.csv", export_tiles),
        Route(A + "/export/summary.json", export_summary),
        Mount("/", app=_frontend(settings)),
    ]
    middleware = [Middleware(SecurityHeaders)]
    if settings.cors_origins:
        middleware.append(
            Middleware(
                CORSMiddleware,
                allow_origins=list(settings.cors_origins),
                allow_methods=["GET", "POST", "DELETE"],
                allow_headers=["content-type"],
            )
        )

    @contextlib.asynccontextmanager
    async def lifespan(app):
        services = Services(settings)
        app.state.services = services
        try:
            yield
        finally:
            services.analyses.shutdown()
            services.slides.close_all()

    return Starlette(
        routes=routes,
        middleware=middleware,
        exception_handlers={AppError: app_error, Exception: unhandled},
        lifespan=lifespan,
    )


app = create_app()
