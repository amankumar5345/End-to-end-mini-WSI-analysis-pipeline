# Architecture

PathoLens has three layers. Each can be used without the ones above it.

| Layer | Location | Depends on | Used by |
|---|---|---|---|
| **Analysis engine** `wsipipe` | `src/wsipipe/` | OpenSlide, OpenCV, NumPy, scikit-image (+ PyTorch for training) | CLI, training, scripts, both apps |
| **Web API** `patholens` | `src/patholens/` | `wsipipe`, Starlette, ONNX Runtime | Web frontend |
| **Web frontend** | `web/` | React, TanStack Virtual (runtime); esbuild, TypeScript (build) | Browser |
| Legacy demo | `app/` | `wsipipe`, Streamlit | Browser |
| Native inference | `cpp/` | ONNX Runtime C++, OpenCV | Command line |

## Why this architecture (decision record D18)

The previous Streamlit demo was functional, but a Streamlit script re-runs top to bottom on every interaction. That makes a canvas slide viewer with smooth pan/zoom, aligned overlays, hover inspection, live progress streaming and page transitions hard to do well. The redesign therefore moved the interface to a React single-page app backed by a small HTTP API, while keeping every algorithm in `wsipipe`.

Choices, and why:

- **Starlette instead of FastAPI.** FastAPI is a layer on top of Starlette and Pydantic. The API is small (about 25 routes) and validates bodies with Pydantic models directly. Using Starlette avoided one dependency, and it was the stack that could be installed and tested in the environment where this was built. Moving to FastAPI later is mechanical: the handlers are plain async functions.
- **Server-Sent Events for progress.** Progress only flows server → browser, so SSE is simpler than WebSockets and works through proxies. Every event is emitted by the worker at the moment the work happens. If the stream drops, the client falls back to polling.
- **One background worker thread.** Analyses are CPU-bound and run one at a time in submission order. This bounds CPU and memory use and makes duplicate runs on the same slide impossible (`409 analysis_in_progress`).
- **esbuild instead of Vite.** Vite uses esbuild for production transforms anyway. A 40-line `build.mjs` keeps the toolchain to two packages (esbuild, TypeScript) and builds in about 0.1 s.
- **Hand-built UI primitives, no component or chart library.** Tailwind, shadcn/ui, framer-motion, Recharts and OpenSeadragon were considered. The interface needs about 20 components, a few SVG chart types and one specialised viewer. Writing these against a token-based CSS design system (`web/src/styles/`) kept the bundle small (≈370 KB minified, mostly React) and the visual language consistent. It also avoided coupling the viewer's coordinate model to a third-party one.
- **A custom canvas viewer instead of OpenSeadragon.** Overlays (tissue mask, patch rectangles, probabilities, hatching for QC rejects) are drawn in the same level-0 coordinate transform as the image tiles. Alignment is therefore exact by construction at every zoom level.
- **The Streamlit demo is kept** (`streamlit run app/Home.py`) and shares the engine fixes.

## Request flow: one analysis

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as API (Starlette)
    participant W as Worker thread
    participant E as wsipipe
    B->>A: POST /api/samples/CMU-1-Small-Region.svs/open
    A-->>B: slide metadata (dims, mpp, levels, viewer pyramid)
    B->>A: POST /api/analyses {slide_id, max_tiles, stain_method, ...}
    A->>W: submit run (status queued)
    A-->>B: 202 snapshot
    B->>A: GET /api/analyses/{id}/events (SSE)
    W->>E: SlideReader, detect_tissue_slide, build_tiles, assess_tile, normalizers
    W-->>A: stage / progress events (appended to run.events)
    A-->>B: event: stage / progress ... event: done
    B->>A: GET /api/analyses/{id}/tiles
    B->>A: GET /api/slides/{sid}/tiles/{k}/{x}/{y}.jpg (viewer)
```

## Slide pixels and memory

- `SlideReader.read_region` reads only the requested rectangle from the chosen pyramid level and pads out-of-bounds areas with white.
- `SlideReader.thumbnail` decodes a level in one piece only up to 16.7 MP. Beyond that it downsamples block by block (fixed in this release, see `docs/failure-analysis.md`).
- The viewer requests 512 px JPEG tiles at power-of-two display levels. Each tile is read from the finest native level at or below that downsample. For huge levels without a matching pyramid level, the tile is cut from a cached 2048 px overview instead. Up to 384 tiles per slide are cached (LRU).
- Analyses use a worker-private reader, so viewer requests never block on a running analysis.
- Each analysis keeps only coordinates, metrics and PNG overviews in memory. At most `PATHOLENS_MAX_ANALYSES` (default 6) finished runs are kept; older ones are evicted, and their summaries stay on disk under `outputs/patholens/`.

## Frontend structure

```
web/src/
  main.tsx              entry; applies saved theme before first paint
  app/App.tsx           shell: collapsible sidebar, top bar, routed page, toasts
  app/routes.ts         hash router (15 pages)
  app/store.tsx         global state: theme, explanation level, slide, analysis, SSE subscription
  lib/api.ts            typed API client + XHR upload with byte progress
  lib/overlays.ts       tiles -> viewer overlay rectangles (footprint = read_size × downsample)
  components/ui.tsx     design-system primitives (Button, Card, Metric, Tabs, Tooltip, Dialog, ...)
  components/viewer.tsx canvas slide viewer
  components/charts.tsx SVG line/bar/histogram/confusion charts
  components/pipeline.tsx animated pipeline flow fed by real stage states
  content/glossary.ts   simple + technical definitions
  pages/*.tsx           one file per page
  styles/tokens.css     colour, type, spacing, motion tokens (dark + light)
```

Motion durations follow the tokens: 140 ms press, 220 ms cards, 300 ms pages, 55 ms stagger, 600 ms charts. Animations use transform and opacity only. All of them switch off under `prefers-reduced-motion` or the Settings toggle. Slide images and overlays are never animated.
