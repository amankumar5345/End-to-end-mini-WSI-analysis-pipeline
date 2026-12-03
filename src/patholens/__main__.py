"""Launch the PathoLens server: ``python -m patholens [--host 127.0.0.1] [--port 8000]``."""

from __future__ import annotations

import argparse
import logging


def main() -> int:
    parser = argparse.ArgumentParser(description="PathoLens AI research workspace")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (0.0.0.0 in Docker)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    print(f"PathoLens AI -> http://{args.host}:{args.port}  (research use only)")
    uvicorn.run("patholens.server:app", host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
