"""Background ONNX inference job with cooperative cancellation.

The worker only touches the job object; Streamlit widgets are driven by the
main script via a polling fragment. Cancellation is checked between batches,
so a long slide can be stopped without killing the session.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.services import inference_service, slides
from app.services.types import PredictionResult, SlideHandle
from wsipipe.tiling.geometry import read_tile, tile_read_size

logger = logging.getLogger("wsipipe.app.jobs")


@dataclass
class InferenceJob:
    handle: SlideHandle
    tiles: pd.DataFrame
    predictor: inference_service.OnnxPredictor
    normalizer: Any | None
    model_key: str
    stain_method: str
    threshold: float
    total: int
    started: float = field(default_factory=time.perf_counter)
    done: int = 0
    records: list[dict] = field(default_factory=list)
    finished: bool = False
    cancelled: bool = False
    error: str | None = None
    elapsed: float = 0.0
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    chunk_size: int = 16

    @property
    def progress(self) -> float:
        return 0.0 if self.total == 0 else min(1.0, self.done / self.total)

    def request_cancel(self) -> None:
        self.cancel.set()

    def frame(self) -> pd.DataFrame:
        with self.lock:
            return pd.DataFrame(self.records)

    def result(self) -> PredictionResult:
        return PredictionResult(
            frame=self.frame(),
            elapsed_seconds=self.elapsed,
            cancelled=self.cancelled,
            model_key=self.model_key,
            stain_method=self.stain_method,
            threshold=self.threshold,
        )


def _run(job: InferenceJob) -> None:
    start = time.perf_counter()
    try:
        with slides.open_reader(job.handle) as reader:
            rows = list(job.tiles.itertuples(index=False))
            for offset in range(0, len(rows), job.chunk_size):
                if job.cancel.is_set():
                    job.cancelled = True
                    break
                chunk = rows[offset : offset + job.chunk_size]
                images = []
                meta = []
                for row in chunk:
                    rgb = read_tile(reader, row)
                    if job.normalizer is not None:
                        rgb = job.normalizer.transform(rgb)
                    images.append(rgb)
                    meta.append(
                        {
                            "tile_id": row.tile_id,
                            "slide_id": row.slide_id,
                            "x": int(row.x),
                            "y": int(row.y),
                            "level": int(row.level),
                            "size": int(row.size),
                            "read_size": tile_read_size(row),
                        }
                    )
                probabilities = job.predictor.predict_batch(images)
                with job.lock:
                    for record, prob in zip(meta, probabilities, strict=True):
                        record["prob"] = float(prob)
                        job.records.append(record)
                    job.done += len(chunk)
    except Exception as exc:
        logger.exception("background inference failed")
        job.error = f"{type(exc).__name__}: {exc}"
    finally:
        job.elapsed = time.perf_counter() - start
        job.finished = True


def start_job(job: InferenceJob) -> InferenceJob:
    thread = threading.Thread(target=_run, args=(job,), daemon=True, name="wsipipe-inference")
    job.thread = thread
    thread.start()
    return job
