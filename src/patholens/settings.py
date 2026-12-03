"""Runtime settings, resolved from environment variables with safe defaults."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _int(env: str, default: int) -> int:
    try:
        return int(os.environ.get(env, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    config_path: Path = field(
        default_factory=lambda: _path("PATHOLENS_CONFIG", ROOT / "configs/default.yaml")
    )
    weights_dir: Path = field(
        default_factory=lambda: _path("PATHOLENS_WEIGHTS_DIR", ROOT / "weights")
    )
    results_dir: Path = field(
        default_factory=lambda: _path("PATHOLENS_RESULTS_DIR", ROOT / "results")
    )
    web_dist: Path = field(default_factory=lambda: _path("PATHOLENS_WEB_DIST", ROOT / "web/dist"))
    output_dir: Path = field(
        default_factory=lambda: _path("PATHOLENS_OUTPUT_DIR", ROOT / "outputs/patholens")
    )
    upload_dir: Path = field(
        default_factory=lambda: _path(
            "PATHOLENS_UPLOAD_DIR", Path(tempfile.gettempdir()) / "patholens-uploads"
        )
    )
    sample_dirs: tuple[Path, ...] = field(
        default_factory=lambda: (
            ROOT / "app/sample_data",
            ROOT / "data/raw/openslide-sample",
            ROOT / "data/raw/openslide-extra",
        )
    )
    max_upload_mb: int = field(default_factory=lambda: _int("PATHOLENS_MAX_UPLOAD_MB", 2048))
    max_tiles_default: int = field(default_factory=lambda: _int("PATHOLENS_MAX_TILES", 400))
    max_tiles_limit: int = field(default_factory=lambda: _int("PATHOLENS_MAX_TILES_LIMIT", 3000))
    max_analyses: int = field(default_factory=lambda: _int("PATHOLENS_MAX_ANALYSES", 6))
    # Comma-separated list of allowed browser origins for cross-origin use (empty =
    # same-origin only, which is all the bundled frontend needs).
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in os.environ.get("PATHOLENS_CORS_ORIGINS", "").split(",") if o.strip()
        )
    )


def get_settings() -> Settings:
    return Settings()
