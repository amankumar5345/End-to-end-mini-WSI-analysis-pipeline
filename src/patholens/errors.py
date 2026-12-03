"""User-facing errors: what happened, why, how to fix it, and whether to retry.

Raw tracebacks are logged on the server and never sent to the browser.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AppError(Exception):
    code: str
    title: str
    detail: str
    hint: str = ""
    status: int = 400
    retryable: bool = False

    def to_dict(self) -> dict:
        return {
            "error": {
                "code": self.code,
                "title": self.title,
                "detail": self.detail,
                "hint": self.hint,
                "retryable": self.retryable,
            }
        }


def not_found(what: str, ident: str) -> AppError:
    return AppError(
        code=f"{what}_not_found",
        title=f"{what.capitalize()} not found",
        detail=f"No {what} with id '{ident}' exists in this server session.",
        hint="It may have been removed or the server restarted. Reload the page and select it again.",
        status=404,
    )


def openslide_missing(exc: Exception) -> AppError:
    return AppError(
        code="openslide_missing",
        title="OpenSlide is not installed",
        detail=f"The native OpenSlide library could not be loaded ({exc}).",
        hint=(
            "Linux: sudo apt-get install libopenslide0. macOS: brew install openslide. "
            "Windows: pip install openslide-bin. Then restart the server."
        ),
        status=503,
    )


def unreadable_slide(name: str, exc: Exception) -> AppError:
    return AppError(
        code="slide_unreadable",
        title="This file could not be read as a slide",
        detail=f"'{name}' could not be opened ({type(exc).__name__}).",
        hint=(
            "The file may be corrupted, truncated by an interrupted download, or in a format "
            "this OpenSlide build does not support. Re-download it or try an .svs/.tif sample."
        ),
        status=422,
    )
