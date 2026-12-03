"""Background analysis runs with real, per-stage progress events.

One worker thread executes runs in order (a bounded CPU budget and no duplicate
work). Every event the browser sees is emitted from this code at the moment the
corresponding work starts, advances or finishes: no timers, no simulated
percentages.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from patholens.errors import AppError, not_found
from patholens.models import ModelRegistry
from patholens.settings import Settings
from patholens.slides import Slide, encode_png, open_reader
from wsipipe.config import Config, QCThresholds, load_config
from wsipipe.qc.metrics import TileQCMetrics, apply_thresholds, assess_tile
from wsipipe.tiling.geometry import read_tile

log = logging.getLogger("patholens.analysis")

STAGES: list[tuple[str, str]] = [
    ("input", "Whole slide image input"),
    ("read", "Slide reading & metadata"),
    ("tissue", "Tissue detection"),
    ("tiling", "Patch extraction"),
    ("qc", "Quality control"),
    ("stain", "Stain normalization"),
    ("inference", "AI model inference"),
    ("heatmap", "Probability heatmap"),
    ("results", "Results & research metrics"),
]
METRIC_COLUMNS = [
    "lap_var",
    "tenengrad",
    "fft_hf_ratio",
    "gray_std",
    "ink_fraction",
    "fold_fraction",
]
QC_REASONS = [
    "blur_laplacian",
    "blur_tenengrad",
    "blur_fft",
    "low_contrast",
    "ink",
    "fold",
    "low_tissue",
]
BATCH = 16


# --- request models ---------------------------------------------------------------


class TissueParams(BaseModel):
    channel: Literal["saturation", "value", "max_sv"] = "saturation"
    threshold_mode: Literal["otsu", "manual"] = "otsu"
    manual_threshold: int = Field(20, ge=0, le=255)
    morph_kernel: int = Field(7, ge=1, le=31)
    min_object_px: int = Field(200, ge=0, le=100_000)


class ThresholdParams(BaseModel):
    lap_var_min: float = Field(100.0, ge=0)
    tenengrad_min: float = Field(100.0, ge=0)
    fft_hf_ratio_min: float = Field(0.005, ge=0, le=1)
    gray_std_min: float = Field(10.0, ge=0)
    max_ink_fraction: float = Field(0.05, ge=0, le=1)
    max_fold_fraction: float = Field(0.30, ge=0, le=1)
    min_tissue_fraction: float = Field(0.5, ge=0, le=1)


class AnalysisRequest(BaseModel):
    slide_id: str
    max_tiles: int = Field(400, ge=1)
    tissue: TissueParams | None = None
    stain_method: Literal["macenko", "reinhard", "none"] = "macenko"
    model_key: str | None = None
    run_inference: bool = True
    tta: bool = True


# --- state -------------------------------------------------------------------------


@dataclass
class Stage:
    key: str
    title: str
    status: str = "pending"  # pending | running | completed | failed | skipped
    started: float | None = None
    ended: float | None = None
    message: str = ""
    progress: dict[str, int] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def seconds(self) -> float | None:
        if self.started is None:
            return None
        return (self.ended or time.time()) - self.started

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["seconds"] = self.seconds
        return d


@dataclass
class Analysis:
    id: str
    slide: Slide
    request: AnalysisRequest
    config: Config
    created: float = field(default_factory=time.time)
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stages: dict[str, Stage] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    cancel_flag: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # results
    tissue: dict[str, Any] = field(default_factory=dict)
    tiles: pd.DataFrame = field(default_factory=pd.DataFrame)
    tiling: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    heatmap_png: bytes | None = None
    images: dict[str, bytes] = field(default_factory=dict)
    _reader: Any = None  # worker-private slide handle
    _tissue_mask: Any = None

    def __post_init__(self) -> None:
        if not self.stages:
            self.stages = {k: Stage(k, t) for k, t in STAGES}

    # -- events ------------------------------------------------------------------
    def emit(self, kind: str, **payload: Any) -> None:
        with self.lock:
            self.events.append({"seq": len(self.events), "t": time.time(), "type": kind, **payload})

    def stage(self, key: str, status: str, message: str = "", **metrics: Any) -> None:
        st = self.stages[key]
        now = time.time()
        if status == "running" and st.started is None:
            st.started = now
        if status in {"completed", "failed", "skipped"}:
            if st.started is None:
                st.started = now
            st.ended = now
        st.status = status
        if message:
            st.message = message
        st.metrics.update(metrics)
        self.emit(
            "stage",
            stage=key,
            status=status,
            message=st.message,
            seconds=st.seconds,
            metrics=st.metrics,
        )

    def progress(self, key: str, done: int, total: int) -> None:
        self.stages[key].progress = {"done": done, "total": total}
        self.emit("progress", stage=key, done=done, total=total)

    def check_cancel(self) -> None:
        if self.cancel_flag.is_set():
            raise _Cancelled()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            seq = len(self.events)
        return {
            "id": self.id,
            "slide": {"id": self.slide.id, "name": self.slide.name},
            "status": self.status,
            "created": self.created,
            "request": self.request.model_dump(),
            "stages": [s.to_dict() for s in self.stages.values()],
            "notices": list(self.notices),
            "error": self.error,
            "tiling": self.tiling,
            "tissue": {k: v for k, v in self.tissue.items() if not isinstance(v, np.ndarray)},
            "model": self.model,
            "summary": self.summary,
            "thresholds": asdict(self.config.qc.thresholds),
            "event_seq": seq,
        }


class _Cancelled(Exception):
    pass


# --- manager ------------------------------------------------------------------------


class AnalysisManager:
    def __init__(self, settings: Settings, models: ModelRegistry):
        self.settings = settings
        self.models = models
        self._runs: dict[str, Analysis] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")
        self.base_config = self._load_base_config()

    def _load_base_config(self) -> Config:
        try:
            return load_config(self.settings.config_path)
        except FileNotFoundError:
            log.warning("config %s missing; using built-in defaults", self.settings.config_path)
            return Config()
        except Exception as exc:
            raise AppError(
                "config_invalid",
                "The pipeline configuration is invalid",
                f"{self.settings.config_path.name}: {exc}",
                "Fix the YAML file or unset PATHOLENS_CONFIG to use configs/default.yaml.",
                status=500,
            ) from exc

    def shutdown(self) -> None:
        for run in self.list():
            run.cancel_flag.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def list(self) -> list[Analysis]:
        with self._lock:
            return list(self._runs.values())

    def get(self, aid: str) -> Analysis:
        with self._lock:
            run = self._runs.get(aid)
        if run is None:
            raise not_found("analysis", aid)
        return run

    def start(self, slide: Slide, req: AnalysisRequest) -> Analysis:
        if req.max_tiles > self.settings.max_tiles_limit:
            raise AppError(
                "too_many_tiles",
                "Patch limit too high",
                f"At most {self.settings.max_tiles_limit} patches can be analysed per run here.",
                "Use the command-line pipeline (python -m wsipipe run) for full-slide runs.",
            )
        with self._lock:
            for run in self._runs.values():
                if run.slide.id == slide.id and run.status in {"queued", "running"}:
                    raise AppError(
                        "analysis_in_progress",
                        "An analysis is already running for this slide",
                        f"Run {run.id} has status '{run.status}'.",
                        "Wait for it to finish or cancel it first.",
                        status=409,
                        retryable=True,
                    )
        cfg = self.base_config
        tissue_cfg = cfg.tissue
        if req.tissue is not None:
            tissue_cfg = replace(cfg.tissue, **req.tissue.model_dump())
        cfg = replace(
            cfg,
            tissue=tissue_cfg,
            tiling=replace(cfg.tiling, max_tiles=0),
            qc=replace(cfg.qc, max_tiles=0),
            stain=replace(cfg.stain, method=req.stain_method),
        )
        run = Analysis(id=uuid.uuid4().hex[:10], slide=slide, request=req, config=cfg)
        run.emit("status", status="queued")
        with self._lock:
            self._runs[run.id] = run
            self._evict()
        self._executor.submit(self._execute, run)
        return run

    def _evict(self) -> None:
        finished = [
            r for r in self._runs.values() if r.status in {"completed", "failed", "cancelled"}
        ]
        finished.sort(key=lambda r: r.created)
        while len(self._runs) > self.settings.max_analyses and finished:
            victim = finished.pop(0)
            self._runs.pop(victim.id, None)

    def cancel(self, aid: str) -> Analysis:
        run = self.get(aid)
        if run.status in {"queued", "running"}:
            run.cancel_flag.set()
            run.emit("log", message="Cancellation requested")
        return run

    # -- execution ------------------------------------------------------------------
    def _execute(self, run: Analysis) -> None:
        current = "input"
        try:
            if run.cancel_flag.is_set():
                raise _Cancelled()
            run.status = "running"
            run.emit("status", status="running")
            for key, func in [
                ("input", self._stage_input),
                ("read", self._stage_read),
                ("tissue", self._stage_tissue),
                ("tiling", self._stage_tiling),
                ("qc", self._stage_qc),
                ("stain_inference", self._stage_stain_and_inference),
                ("heatmap", self._stage_heatmap),
                ("results", self._stage_results),
            ]:
                current = "inference" if key == "stain_inference" else key
                run.check_cancel()
                func(run)
            run.status = "completed"
        except _Cancelled:
            run.status = "cancelled"
            self._skip_remaining(run, "Cancelled by the user before this stage finished.")
        except AppError as exc:
            run.status = "failed"
            run.error = exc.to_dict()["error"]
            self._fail(run, current, exc.detail)
        except MemoryError:
            run.status = "failed"
            run.error = {
                "code": "out_of_memory",
                "title": "Not enough memory",
                "detail": "The server ran out of memory while processing this slide.",
                "hint": "Lower the patch limit or close other analyses, then retry.",
                "retryable": True,
            }
            self._fail(run, current, "Out of memory.")
        except Exception as exc:  # pragma: no cover - defensive; logged with traceback
            ref = uuid.uuid4().hex[:8]
            log.error("analysis %s failed [%s]\n%s", run.id, ref, traceback.format_exc())
            run.status = "failed"
            run.error = {
                "code": "internal_error",
                "title": "The analysis stopped unexpectedly",
                "detail": f"{type(exc).__name__} during '{current}'. Server log reference: {ref}.",
                "hint": "Retry once. If it fails again, check the server log for this reference.",
                "retryable": True,
            }
            self._fail(run, current, f"{type(exc).__name__} (log ref {ref})")
        finally:
            if run._reader is not None:
                try:
                    run._reader.close()
                except Exception:  # pragma: no cover
                    log.warning("could not close worker reader for %s", run.id)
                run._reader = None
            run.emit("status", status=run.status, error=run.error)
            run.emit("done", status=run.status)

    def _fail(self, run: Analysis, key: str, message: str) -> None:
        for k in ["stain", "inference"] if key == "inference" else [key]:
            if run.stages[k].status in {"running", "pending"}:
                run.stage(k, "failed", message)
        self._skip_remaining(run, "Not run because an earlier stage failed.")

    def _skip_remaining(self, run: Analysis, reason: str) -> None:
        for st in run.stages.values():
            if st.status in {"pending", "running"}:
                run.stage(st.key, "skipped", reason)

    # stage 1
    def _stage_input(self, run: Analysis) -> None:
        run.stage("input", "running")
        s = run.slide
        if not s.path.exists():
            raise AppError("slide_missing", "Slide file missing", f"{s.name} no longer exists.")
        run.stage(
            "input",
            "completed",
            f"{s.name} ({s.size_bytes / 2**20:.1f} MB, {s.source})",
            file_mb=round(s.size_bytes / 2**20, 2),
            source=s.source,
            format=s.path.suffix,
        )

    # stage 2
    def _stage_read(self, run: Analysis) -> None:
        run.stage("read", "running")
        meta = run.slide.metadata()
        run._reader = open_reader(run.slide.path, run.slide.kind)  # worker-private handle
        if meta.get("mpp") is None:
            raise AppError(
                "missing_mpp",
                "Slide resolution unknown",
                "The slide has neither microns-per-pixel nor objective-power metadata.",
                "Patches cannot be extracted at a known magnification. Use a slide with "
                "scanner metadata (e.g. Aperio .svs).",
                status=422,
            )
        if meta.get("mpp_assumed"):
            run.notices.append(
                "Plain image without scanner metadata: 0.5 um/px (20x) is assumed, so "
                "physical sizes are approximate."
            )
        run.stage(
            "read",
            "completed",
            f"{meta['width']:,} x {meta['height']:,} px, {len(meta['levels'])} pyramid level(s)",
            width=meta["width"],
            height=meta["height"],
            levels=len(meta["levels"]),
            mpp=meta["mpp"],
            vendor=meta["vendor"],
        )

    # stage 3
    def _stage_tissue(self, run: Analysis) -> None:
        from wsipipe.tissue.detect import detect_tissue_slide, overlay_mask

        run.stage("tissue", "running")
        cfg = run.config
        reader = run._reader
        tm, thumb, debug = detect_tissue_slide(
            reader, cfg.tissue, max_px=cfg.io.mask_max_px, return_debug=True
        )
        mask = tm.mask
        n_regions = int(cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1)
        frac = float(tm.tissue_fraction)
        run.tissue = {
            "mask": mask,
            "scale_x": tm.scale_x,
            "scale_y": tm.scale_y,
            "fraction": frac,
            "background_fraction": 1.0 - frac,
            "regions": n_regions,
            "otsu_threshold": float(debug["thresh"]),
            "mask_shape": list(mask.shape),
            "config": asdict(cfg.tissue),
        }
        run.images["tissue_thumbnail"] = encode_png(thumb)
        run.images["tissue_mask"] = encode_png((mask * 255).astype(np.uint8))
        run.images["tissue_overlay"] = encode_png(overlay_mask(thumb, mask, color=(34, 211, 238)))
        signal = debug["signal"]
        run.images["tissue_signal"] = encode_png(np.ascontiguousarray(signal).astype(np.uint8))
        msg = f"{frac * 100:.1f}% tissue in {n_regions} region(s)"
        if tm.is_empty:
            msg = "No tissue detected (blank or near-blank slide)"
            run.notices.append(
                "No tissue was detected. The slide may be blank or very faint; try the "
                "'max_sv' channel or a manual threshold on the Tissue Detection page."
            )
        run.stage(
            "tissue",
            "completed",
            msg,
            tissue_fraction=frac,
            regions=n_regions,
            otsu_threshold=float(debug["thresh"]),
        )
        run._tissue_mask = tm

    # stage 4
    def _stage_tiling(self, run: Analysis) -> None:
        from wsipipe.pipeline import sample_tiles
        from wsipipe.tiling.tiler import build_tiles

        run.stage("tiling", "running")
        cfg = run.config
        reader = run._reader
        grid = build_tiles(
            reader, run._tissue_mask, cfg.tiling, target_mpp=cfg.io.target_mpp, seed=cfg.seed
        )
        available = len(grid.tiles)
        tiles = sample_tiles(grid.tiles, run.request.max_tiles, seed=cfg.seed).reset_index(
            drop=True
        )
        run.tiling = {
            "available": available,
            "sampled": len(tiles),
            "capped": available > len(tiles),
            "cap": run.request.max_tiles,
            "tile_size": int(cfg.tiling.tile_size_px),
            "read_size": int(tiles["read_size"].iloc[0]) if len(tiles) else None,
            "level": int(grid.level),
            "downsample": float(grid.downsample),
            "mpp": float(grid.mpp),
            "target_mpp": float(cfg.io.target_mpp),
            "tissue_threshold": float(cfg.tiling.tissue_threshold),
            "seed": int(cfg.seed),
        }
        if run.tiling["capped"]:
            run.notices.append(
                f"Only {len(tiles):,} of {available:,} tissue patches were analysed (random, "
                f"seeded sample). The rest of the slide was not analysed."
            )
        if run.tiling["read_size"] and run.tiling["read_size"] != run.tiling["tile_size"]:
            run.notices.append(
                f"No pyramid level matches {cfg.io.target_mpp} um/px, so each patch is read at "
                f"{run.tiling['read_size']} px and resized to {run.tiling['tile_size']} px."
            )
        run.tiles = tiles
        run.stage(
            "tiling",
            "completed",
            f"{len(tiles):,} of {available:,} patches selected" if available else "0 patches",
            available=available,
            sampled=len(tiles),
        )

    # stage 5
    def _stage_qc(self, run: Analysis) -> None:
        tiles = run.tiles
        if tiles.empty:
            run.stage("qc", "skipped", "No patches to check.")
            return
        run.stage("qc", "running")
        thresholds = run.config.qc.thresholds
        reader = run._reader
        records = []
        total = len(tiles)
        for i, row in enumerate(tiles.itertuples(index=False), start=1):
            if i % 8 == 0:
                run.check_cancel()
            m = assess_tile(
                read_tile(reader, row), thresholds, tissue_fraction=float(row.tissue_fraction)
            )
            rec = {k: _finite(getattr(m, k)) for k in METRIC_COLUMNS}
            rec["passed"] = bool(m.passed)
            rec["reasons"] = "|".join(m.reasons)
            records.append(rec)
            if i % 10 == 0 or i == total:
                run.progress("qc", i, total)
        qc = pd.DataFrame(records)
        run.tiles = pd.concat([tiles.reset_index(drop=True), qc], axis=1)
        run.tiles["prob"] = np.nan
        passed = int(qc["passed"].sum())
        counts = {r: int(qc["reasons"].str.contains(r, regex=False).sum()) for r in QC_REASONS}
        run.stage(
            "qc",
            "completed",
            f"{passed:,} of {total:,} patches passed",
            passed=passed,
            rejected=total - passed,
            pass_rate=passed / total,
            reason_counts=counts,
        )

    # stages 6 + 7 (interleaved per batch)
    def _stage_stain_and_inference(self, run: Analysis) -> None:
        req = run.request
        tiles = run.tiles
        passed = (
            tiles.index[tiles.get("passed", pd.Series(dtype=bool)).fillna(False).astype(bool)]
            if not tiles.empty
            else []
        )
        if not req.run_inference:
            run.stage("stain", "skipped", "Inference was not requested.")
            run.stage("inference", "skipped", "Inference was not requested.")
            return
        if len(passed) == 0:
            run.stage("stain", "skipped", "No QC-passed patches.")
            run.stage("inference", "skipped", "No QC-passed patches.")
            return
        key = req.model_key or self.models.default_key()
        if key is None:
            msg = (
                "No real CAMELYON16 model found in weights/. Inference was skipped; the "
                "synthetic smoke-test model is never used as a substitute."
            )
            run.notices.append(msg)
            run.stage("stain", "skipped", "Runs together with inference.")
            run.stage("inference", "skipped", msg)
            return
        predictor, info = self.models.get(key)
        run.model = {
            k: info.get(k)
            for k in (
                "key",
                "label",
                "provenance",
                "is_real",
                "is_synthetic",
                "arch",
                "input_size",
                "sha256",
                "size_mb",
                "threshold",
                "threshold_source",
                "runtime",
                "precision",
            )
        }
        run.model["tta"] = req.tta
        if info.get("is_synthetic"):
            run.notices.append(
                "The selected model was trained on SYNTHETIC tiles. Its probabilities are "
                "meaningless for real tissue; this run only exercises the code path."
            )

        # stain normalizer
        run.stage("stain", "running")
        t0 = time.perf_counter()
        normalizer = None
        method = req.stain_method
        if method != "none":
            ref_path = self.settings.root / (
                run.config.stain.reference or "assets/stain_reference.png"
            )
            ref = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
            if ref is None:
                raise AppError(
                    "stain_reference_missing",
                    "Stain reference missing",
                    f"{ref_path.name} could not be read.",
                    "Restore assets/stain_reference.png or choose 'none'.",
                )
            ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
            if method == "macenko":
                from wsipipe.stain.macenko import MacenkoNormalizer

                normalizer = MacenkoNormalizer(
                    ref,
                    beta=run.config.stain.beta,
                    alpha=run.config.stain.alpha,
                    seed=run.config.seed,
                )
            else:
                from wsipipe.stain.reinhard import ReinhardNormalizer

                normalizer = ReinhardNormalizer(ref)
        fit_s = time.perf_counter() - t0
        run.stage("inference", "running")

        reader = run._reader
        idx = list(passed)
        total = len(idx)
        stain_s = 0.0
        model_s = 0.0
        read_s = 0.0
        fallbacks = 0
        probs = np.full(len(tiles), np.nan, dtype=np.float64)
        for start in range(0, total, BATCH):
            run.check_cancel()
            chunk = idx[start : start + BATCH]
            images = []
            for i in chunk:
                t = time.perf_counter()
                rgb = read_tile(reader, tiles.loc[i])
                read_s += time.perf_counter() - t
                if normalizer is not None:
                    t = time.perf_counter()
                    rgb, fb = normalizer.transform_with_status(rgb)
                    stain_s += time.perf_counter() - t
                    fallbacks += int(fb)
                images.append(rgb)
            t = time.perf_counter()
            p = predictor.predict(images, tta=req.tta)
            model_s += time.perf_counter() - t
            probs[chunk] = p
            done = min(start + BATCH, total)
            run.progress("stain", done, total)
            run.progress("inference", done, total)
        run.tiles["prob"] = probs
        stain_msg = "skipped (method 'none')"
        if normalizer is not None:
            stain_msg = (
                f"{method.capitalize()}: {total - fallbacks:,} normalized, "
                f"{fallbacks:,} unchanged (too little stain)"
            )
        run.stage(
            "stain",
            "completed",
            stain_msg,
            method=method,
            fit_seconds=fit_s,
            normalize_seconds=stain_s,
            fallbacks=fallbacks,
        )
        elapsed = run.stages["inference"].seconds or 0.0
        run.stage(
            "inference",
            "completed",
            f"{total:,} patches scored",
            scored=total,
            model_seconds=model_s,
            read_seconds=read_s,
            throughput=total / elapsed if elapsed else None,
            ms_per_patch=1000 * model_s / total,
            tta_views=4 if req.tta else 1,
        )

    # stage 8
    def _stage_heatmap(self, run: Analysis) -> None:
        if run.tiles.empty or run.tiles["prob"].notna().sum() == 0:
            run.stage("heatmap", "skipped", "No model probabilities to map.")
            return
        from wsipipe.infer.heatmap import build_probability_map

        run.stage("heatmap", "running")
        meta = run.slide.metadata()
        thumb = run.slide.thumbnail(1600)
        scored = run.tiles[run.tiles["prob"].notna()]
        ds = {i: lv["downsample"] for i, lv in enumerate(meta["levels"])}
        prob, covered = build_probability_map(
            scored, thumb.shape[:2], (meta["width"], meta["height"]), ds
        )
        colour = cv2.applyColorMap(
            np.clip(np.nan_to_num(prob) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS
        )
        colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB).astype(np.float32)
        out = thumb.astype(np.float32).copy()
        out[covered] = 0.5 * out[covered] + 0.5 * colour[covered]
        run.heatmap_png = encode_png(np.clip(out, 0, 255).astype(np.uint8))
        p = scored["prob"].astype(float)
        thr = float((run.model or {}).get("threshold") or 0.5)
        run.stage(
            "heatmap",
            "completed",
            f"{len(p):,} patch probabilities mapped",
            mean=float(p.mean()),
            max=float(p.max()),
            p95=float(np.percentile(p, 95)),
            above_threshold=int((p >= thr).sum()),
            threshold=thr,
        )

    # stage 9
    def _stage_results(self, run: Analysis) -> None:
        run.stage("results", "running")
        tiles = run.tiles
        qc = run.stages["qc"].metrics
        hm = run.stages["heatmap"].metrics
        inf = run.stages["inference"]
        inf_seconds = inf.seconds if inf.status == "completed" else None
        run.summary = {
            "slide": run.slide.name,
            "tissue_fraction": run.tissue.get("fraction"),
            "patches_available": run.tiling.get("available", 0),
            "patches_extracted": len(tiles),
            "patches_qc_passed": qc.get("passed", 0),
            "patches_scored": int(tiles["prob"].notna().sum()) if "prob" in tiles else 0,
            "qc_pass_rate": qc.get("pass_rate"),
            "inference_seconds": inf_seconds,
            "mean_probability": hm.get("mean"),
            "max_probability": hm.get("max"),
            "above_threshold": hm.get("above_threshold"),
            "threshold": hm.get("threshold"),
            "total_seconds": sum(s.seconds or 0 for s in run.stages.values() if s.key != "results"),
            "model": run.model,
            "sampled": run.tiling.get("capped", False),
            "disclaimer": "Research inference output. Not a diagnosis.",
        }
        out_dir = self.settings.output_dir / run.id
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {**run.snapshot(), "summary": run.summary}
            (out_dir / "summary.json").write_text(
                json.dumps(payload, indent=2, default=_json), encoding="utf-8"
            )
            tiles.to_csv(out_dir / "tiles.csv", index=False)
            saved = (
                str(out_dir.relative_to(self.settings.root))
                if self.settings.root in out_dir.parents
                else str(out_dir)
            )
        except OSError as exc:
            saved = None
            run.notices.append(f"Results could not be saved to disk ({exc.strerror}).")
        run.summary["saved_to"] = saved
        run.stage("results", "completed", f"Saved to {saved}" if saved else "Not saved")

    # -- queries --------------------------------------------------------------------
    def tiles_json(self, run: Analysis) -> list[dict[str, Any]]:
        if run.tiles.empty:
            return []
        df = run.tiles.copy()
        df = df.replace({np.nan: None})
        return df.to_dict(orient="records")

    @staticmethod
    def explore_qc(run: Analysis, thresholds: ThresholdParams) -> dict[str, Any]:
        if run.tiles.empty or "passed" not in run.tiles:
            raise AppError("qc_not_ready", "Quality control has not finished", "No QC metrics yet.")
        thr = QCThresholds(**thresholds.model_dump())
        passed, reasons = [], []
        for row in run.tiles.itertuples(index=False):
            vals = {k: getattr(row, k) for k in METRIC_COLUMNS}
            m = TileQCMetrics(
                **{k: float("nan") if v is None else float(v) for k, v in vals.items()},
                tissue_fraction=float(row.tissue_fraction),
            )
            r = apply_thresholds(m, thr)
            passed.append(r.passed)
            reasons.append("|".join(r.reasons))
        n = len(passed)
        counts = {k: sum(k in r for r in reasons) for k in QC_REASONS}
        return {
            "thresholds": thresholds.model_dump(),
            "passed": passed,
            "reasons": reasons,
            "pass_count": int(sum(passed)),
            "pass_rate": sum(passed) / n if n else 0.0,
            "reason_counts": counts,
            "note": "Exploration only: the saved run and its model scores are unchanged.",
        }

    def recent_saved(self, limit: int = 5) -> list[dict[str, Any]]:
        root = self.settings.output_dir
        if not root.exists():
            return []
        items = []
        for p in sorted(root.glob("*/summary.json"), key=lambda q: q.stat().st_mtime, reverse=True)[
            :limit
        ]:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "id": data.get("id"),
                        "created": data.get("created"),
                        "status": data.get("status"),
                        "summary": data.get("summary"),
                        "path": str(p.parent.name),
                    }
                )
            except (OSError, ValueError):
                continue
        return items


def _finite(v: float) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def _json(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (np.ndarray,)):
        return None
    if isinstance(o, Path):
        return str(o)
    return str(o)
