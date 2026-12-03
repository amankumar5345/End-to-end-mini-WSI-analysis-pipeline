"""PathoLens AI: web workspace and HTTP API over the ``wsipipe`` analysis engine.

``wsipipe`` holds every scientific algorithm (reading, tissue detection, tiling,
QC, stain normalization, inference). This package only orchestrates it for the
browser: it never re-implements an algorithm.

Research prototype. Not a medical device. Not clinically validated.
"""

__version__ = "1.0.0"

DISCLAIMER = (
    "This project is a research and educational prototype. It is not a medical device, "
    "has not been clinically validated, and must not be used for diagnosis, triage, "
    "treatment decisions or patient care."
)
