// Canvas whole-slide viewer: tiled pyramid streaming, overlays in level-0 coordinates,
// minimap, keyboard/mouse/touch navigation. Overlays share one transform with the
// tiles, so masks and patch rectangles stay aligned at every zoom level.
import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { urls, type SlideMeta } from "../lib/api";
import { clamp } from "../lib/format";
import { Icon } from "./icons";
import { prefersReducedMotion } from "./ui";

export interface RectItem {
  x: number;
  y: number;
  extent: number;
  fill?: string;
  stroke?: string;
  hatch?: boolean;
  index: number;
}

export type Overlay =
  | { type: "mask"; id: string; url: string; color: [number, number, number]; opacity: number }
  | { type: "rects"; id: string; items: RectItem[]; opacity: number; lineWidth?: number };

interface View {
  cx: number;
  cy: number;
  scale: number; // screen CSS px per level-0 px
}

export function SlideViewer({
  slide,
  overlays = [],
  selected,
  onSelect,
  renderTooltip,
  height,
  label,
}: {
  slide: SlideMeta;
  overlays?: Overlay[];
  selected?: number | null;
  onSelect?: (index: number | null) => void;
  renderTooltip?: (index: number) => ReactNode;
  height?: number | string;
  label: string;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const mini = useRef<HTMLCanvasElement>(null);
  const view = useRef<View>({ cx: slide.width / 2, cy: slide.height / 2, scale: 0.1 });
  const size = useRef({ w: 800, h: 500 });
  const tiles = useRef(new Map<string, HTMLImageElement>());
  const masks = useRef(new Map<string, HTMLCanvasElement | "loading">());
  const thumb = useRef<HTMLImageElement | null>(null);
  const raf = useRef(0);
  const overlaysRef = useRef(overlays);
  const selectedRef = useRef(selected);
  const [hud, setHud] = useState({ scale: 0.1, x: null as number | null, y: null as number | null });
  const [hover, setHover] = useState<{ index: number; px: number; py: number } | null>(null);
  const hatch = useRef<CanvasPattern | null>(null);
  const levels = slide.viewer.levels;
  const maxK = levels.length - 1;
  const T = slide.viewer.tile_size;

  overlaysRef.current = overlays;
  selectedRef.current = selected;

  const fitScale = useCallback(() => Math.min(size.current.w / slide.width, size.current.h / slide.height) * 0.94, [slide]);

  const schedule = useCallback(() => {
    cancelAnimationFrame(raf.current);
    raf.current = requestAnimationFrame(() => draw());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadTile = (k: number, tx: number, ty: number) => {
    const key = `${k}/${tx}/${ty}`;
    let img = tiles.current.get(key);
    if (!img) {
      img = new Image();
      img.decoding = "async";
      img.onload = schedule;
      img.src = urls.tile(slide.id, k, tx, ty);
      tiles.current.set(key, img);
      if (tiles.current.size > 400) {
        const first = tiles.current.keys().next().value as string;
        tiles.current.delete(first);
      }
    }
    return img.complete && img.naturalWidth ? img : null;
  };

  const maskCanvas = (o: Extract<Overlay, { type: "mask" }>) => {
    const key = o.url + o.color.join(",");
    const got = masks.current.get(key);
    if (got && got !== "loading") return got;
    if (!got) {
      masks.current.set(key, "loading");
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
        const ctx = c.getContext("2d")!;
        ctx.drawImage(img, 0, 0);
        const d = ctx.getImageData(0, 0, c.width, c.height);
        for (let i = 0; i < d.data.length; i += 4) {
          const on = d.data[i] > 127;
          d.data[i] = o.color[0];
          d.data[i + 1] = o.color[1];
          d.data[i + 2] = o.color[2];
          d.data[i + 3] = on ? 255 : 0;
        }
        ctx.putImageData(d, 0, 0);
        masks.current.set(key, c);
        schedule();
      };
      img.src = o.url;
    }
    return null;
  };

  function draw() {
    const c = canvas.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    const { w, h } = size.current;
    const v = view.current;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    const toX = (x: number) => (x - v.cx) * v.scale + w / 2;
    const toY = (y: number) => (y - v.cy) * v.scale + h / 2;
    const x0 = v.cx - w / 2 / v.scale;
    const y0 = v.cy - h / 2 / v.scale;
    const x1 = v.cx + w / 2 / v.scale;
    const y1 = v.cy + h / 2 / v.scale;

    // slide footprint (white glass) so partially loaded views are not black holes
    ctx.fillStyle = "#f8f8f6";
    ctx.fillRect(toX(0), toY(0), slide.width * v.scale, slide.height * v.scale);

    const drawLevel = (k: number) => {
      const d = 2 ** k;
      const span = T * d;
      const lv = levels[k];
      const tx0 = Math.max(0, Math.floor(x0 / span));
      const ty0 = Math.max(0, Math.floor(y0 / span));
      const tx1 = Math.min(Math.ceil(lv.width / T) - 1, Math.floor(x1 / span));
      const ty1 = Math.min(Math.ceil(lv.height / T) - 1, Math.floor(y1 / span));
      for (let ty = ty0; ty <= ty1; ty++)
        for (let tx = tx0; tx <= tx1; tx++) {
          const img = loadTile(k, tx, ty);
          if (!img) continue;
          // Snap to whole device pixels and overlap by one pixel so tile seams never show.
          const px = Math.floor(toX(tx * span));
          const py = Math.floor(toY(ty * span));
          const pw = Math.ceil(toX(tx * span + img.naturalWidth * d)) - px + 1;
          const ph = Math.ceil(toY(ty * span + img.naturalHeight * d)) - py + 1;
          ctx.drawImage(img, px, py, pw, ph);
        }
    };
    drawLevel(maxK);
    const k = clamp(Math.floor(Math.log2(1 / v.scale)), 0, maxK);
    if (k < maxK) {
      if (k + 1 < maxK) drawLevel(k + 1);
      drawLevel(k);
    }

    for (const o of overlaysRef.current) {
      if (o.opacity <= 0) continue;
      if (o.type === "mask") {
        const m = maskCanvas(o);
        if (!m) continue;
        ctx.save();
        ctx.globalAlpha = o.opacity;
        ctx.drawImage(m, toX(0), toY(0), slide.width * v.scale, slide.height * v.scale);
        ctx.restore();
      } else {
        ctx.save();
        ctx.globalAlpha = o.opacity;
        ctx.lineWidth = o.lineWidth ?? 1;
        for (const it of o.items) {
          if (it.x + it.extent < x0 || it.x > x1 || it.y + it.extent < y0 || it.y > y1) continue;
          const px = toX(it.x);
          const py = toY(it.y);
          const s = Math.max(1, it.extent * v.scale);
          if (it.fill) {
            ctx.fillStyle = it.fill;
            ctx.fillRect(px, py, s, s);
          }
          if (it.hatch) {
            if (!hatch.current) {
              const p = document.createElement("canvas");
              p.width = p.height = 8;
              const pc = p.getContext("2d")!;
              pc.strokeStyle = "rgba(148,163,184,0.95)";
              pc.lineWidth = 2;
              pc.beginPath();
              pc.moveTo(0, 8);
              pc.lineTo(8, 0);
              pc.stroke();
              hatch.current = ctx.createPattern(p, "repeat");
            }
            if (hatch.current) {
              ctx.fillStyle = hatch.current;
              ctx.fillRect(px, py, s, s);
            }
          }
          if (it.stroke && s > 3) {
            ctx.strokeStyle = it.stroke;
            ctx.strokeRect(px + 0.5, py + 0.5, s - 1, s - 1);
          }
        }
        ctx.restore();
      }
    }
    const sel = selectedRef.current;
    if (sel !== null && sel !== undefined) {
      for (const o of overlaysRef.current)
        if (o.type === "rects") {
          const it = o.items.find((i) => i.index === sel);
          if (it) {
            const s = Math.max(6, it.extent * v.scale);
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = "#fff";
            ctx.strokeRect(toX(it.x) - 2, toY(it.y) - 2, s + 4, s + 4);
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = "#6366F1";
            ctx.strokeRect(toX(it.x) - 2, toY(it.y) - 2, s + 4, s + 4);
            break;
          }
        }
    }
    drawMini();
    setHud((hh) => (hh.scale === v.scale ? hh : { ...hh, scale: v.scale }));
  }

  function drawMini() {
    const m = mini.current;
    const img = thumb.current;
    if (!m || !img || !img.naturalWidth) return;
    const ctx = m.getContext("2d")!;
    const mw = m.width;
    const mh = m.height;
    ctx.clearRect(0, 0, mw, mh);
    ctx.drawImage(img, 0, 0, mw, mh);
    const v = view.current;
    const { w, h } = size.current;
    const sx = mw / slide.width;
    const sy = mh / slide.height;
    ctx.strokeStyle = "#22D3EE";
    ctx.lineWidth = 2;
    ctx.strokeRect((v.cx - w / 2 / v.scale) * sx, (v.cy - h / 2 / v.scale) * sy, (w / v.scale) * sx, (h / v.scale) * sy);
  }

  const constrain = () => {
    const v = view.current;
    const fit = fitScale();
    v.scale = clamp(v.scale, fit * 0.5, 4);
    v.cx = clamp(v.cx, 0, slide.width);
    v.cy = clamp(v.cy, 0, slide.height);
  };

  const animateTo = (target: Partial<View>) => {
    const v = view.current;
    const start = { ...v };
    const end = { ...v, ...target };
    if (prefersReducedMotion()) {
      Object.assign(v, end);
      constrain();
      schedule();
      return;
    }
    const t0 = performance.now();
    const step = (t: number) => {
      const p = Math.min(1, (t - t0) / 240);
      const e = 1 - Math.pow(1 - p, 3);
      v.cx = start.cx + (end.cx - start.cx) * e;
      v.cy = start.cy + (end.cy - start.cy) * e;
      v.scale = start.scale * Math.pow(end.scale / start.scale, e);
      constrain();
      draw();
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };

  const zoomAt = (factor: number, sxp?: number, syp?: number) => {
    const v = view.current;
    const { w, h } = size.current;
    const px = sxp ?? w / 2;
    const py = syp ?? h / 2;
    const wx = v.cx + (px - w / 2) / v.scale;
    const wy = v.cy + (py - h / 2) / v.scale;
    const fit = fitScale();
    const ns = clamp(v.scale * factor, fit * 0.5, 4);
    v.cx = wx - (px - w / 2) / ns;
    v.cy = wy - (py - h / 2) / ns;
    v.scale = ns;
    constrain();
    schedule();
  };

  const fit = () => animateTo({ cx: slide.width / 2, cy: slide.height / 2, scale: fitScale() });

  // size + initial fit
  useEffect(() => {
    const el = canvas.current!;
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect();
      const first = size.current.w === 800 && size.current.h === 500;
      size.current = { w: r.width, h: r.height };
      const dpr = window.devicePixelRatio || 1;
      el.width = Math.round(r.width * dpr);
      el.height = Math.round(r.height * dpr);
      if (first) view.current = { cx: slide.width / 2, cy: slide.height / 2, scale: fitScale() };
      constrain();
      draw();
    });
    ro.observe(el);
    const t = new Image();
    t.onload = () => {
      thumb.current = t;
      const m = mini.current;
      if (m) {
        // Fit the overview inside 168 x 130 px whatever the slide's aspect ratio.
        const k = Math.min(168 / slide.width, 130 / slide.height);
        m.width = Math.round(slide.width * k);
        m.height = Math.round(slide.height * k);
      }
      drawMini();
    };
    t.src = urls.thumbnail(slide.id, 512);
    return () => {
      ro.disconnect();
      cancelAnimationFrame(raf.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [slide.id]);

  useEffect(() => {
    tiles.current.clear();
    view.current = { cx: slide.width / 2, cy: slide.height / 2, scale: fitScale() };
    schedule();
  }, [slide.id, fitScale, schedule]);

  useEffect(() => schedule(), [overlays, selected, schedule]);

  // wheel (non-passive so the page does not scroll)
  useEffect(() => {
    const el = canvas.current!;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoomAt(Math.pow(1.0018, -e.deltaY), e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [slide.id]);

  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const pinch = useRef<number | null>(null);

  const hitTest = (px: number, py: number) => {
    const v = view.current;
    const { w, h } = size.current;
    const wx = v.cx + (px - w / 2) / v.scale;
    const wy = v.cy + (py - h / 2) / v.scale;
    for (const o of overlaysRef.current)
      if (o.type === "rects" && o.opacity > 0)
        for (const it of o.items) if (wx >= it.x && wx < it.x + it.extent && wy >= it.y && wy < it.y + it.extent) return { it, wx, wy };
    return { it: null, wx, wy };
  };

  const onPointerDown = (e: PointerEvent) => {
    (e.target as Element).setPointerCapture(e.pointerId);
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    drag.current = { x: e.clientX, y: e.clientY, moved: false };
  };
  const onPointerMove = (e: PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    if (pointers.current.has(e.pointerId)) pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.current.size === 2) {
      const [a, b] = [...pointers.current.values()];
      const dist = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch.current) zoomAt(dist / pinch.current, (a.x + b.x) / 2 - r.left, (a.y + b.y) / 2 - r.top);
      pinch.current = dist;
      return;
    }
    if (drag.current) {
      const dx = e.clientX - drag.current.x;
      const dy = e.clientY - drag.current.y;
      if (Math.abs(dx) + Math.abs(dy) > 2) drag.current.moved = true;
      drag.current.x = e.clientX;
      drag.current.y = e.clientY;
      view.current.cx -= dx / view.current.scale;
      view.current.cy -= dy / view.current.scale;
      constrain();
      schedule();
      setHover(null);
    } else {
      const { it, wx, wy } = hitTest(px, py);
      setHud((hh) => ({ ...hh, x: wx, y: wy }));
      setHover(it ? { index: it.index, px, py } : null);
    }
  };
  const onPointerUp = (e: PointerEvent) => {
    pointers.current.delete(e.pointerId);
    if (pointers.current.size < 2) pinch.current = null;
    const d = drag.current;
    drag.current = null;
    if (d && !d.moved && onSelect) {
      const r = canvas.current!.getBoundingClientRect();
      const { it } = hitTest(e.clientX - r.left, e.clientY - r.top);
      onSelect(it ? it.index : null);
    }
  };

  const onKey = (e: KeyboardEvent) => {
    const step = 80 / view.current.scale;
    const map: Record<string, () => void> = {
      "+": () => zoomAt(1.4),
      "=": () => zoomAt(1.4),
      "-": () => zoomAt(1 / 1.4),
      "0": fit,
      ArrowLeft: () => animateTo({ cx: view.current.cx - step }),
      ArrowRight: () => animateTo({ cx: view.current.cx + step }),
      ArrowUp: () => animateTo({ cy: view.current.cy - step }),
      ArrowDown: () => animateTo({ cy: view.current.cy + step }),
    };
    const fn = map[e.key];
    if (fn) {
      e.preventDefault();
      fn();
    }
  };

  const onMini = (e: PointerEvent) => {
    if (e.buttons !== 1 && e.type !== "pointerdown") return;
    const r = mini.current!.getBoundingClientRect();
    view.current.cx = ((e.clientX - r.left) / r.width) * slide.width;
    view.current.cy = ((e.clientY - r.top) / r.height) * slide.height;
    constrain();
    schedule();
  };

  const mag = slide.objective_power ? slide.objective_power * hud.scale : null;
  const um = slide.mpp;

  return (
    <div
      className="viewer"
      ref={wrap}
      style={{ height }}
      tabIndex={0}
      role="application"
      aria-roledescription="slide viewer"
      aria-label={`${label}. Use + and - to zoom, arrow keys to pan, 0 to fit.`}
      onKeyDown={onKey}
    >
      <canvas
        className="main-canvas"
        ref={canvas}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={() => setHover(null)}
        onDoubleClick={(e) => {
          const r = canvas.current!.getBoundingClientRect();
          zoomAt(2, e.clientX - r.left, e.clientY - r.top);
        }}
      />
      <div className="viewer-tools">
        <ToolBtn icon="zoomIn" label="Zoom in (+)" onClick={() => zoomAt(1.6)} />
        <ToolBtn icon="zoomOut" label="Zoom out (-)" onClick={() => zoomAt(1 / 1.6)} />
        <ToolBtn icon="fit" label="Fit to screen (0)" onClick={fit} />
        <ToolBtn
          icon="maximize"
          label="Fullscreen"
          onClick={() => {
            const el = wrap.current;
            if (!el) return;
            if (document.fullscreenElement) document.exitFullscreen();
            else el.requestFullscreen?.().catch(() => undefined);
          }}
        />
      </div>
      <div className="viewer-hud" aria-live="off">
        <span className="hud-chip">zoom {(hud.scale * 100).toFixed(hud.scale < 0.1 ? 1 : 0)}%</span>
        {mag !== null && <span className="hud-chip">≈ {mag.toFixed(mag < 1 ? 2 : 1)}× view</span>}
        {hud.x !== null && hud.y !== null && hud.x >= 0 && hud.y >= 0 && hud.x <= slide.width && hud.y <= slide.height && (
          <span className="hud-chip">
            x {Math.round(hud.x).toLocaleString("en-US")} · y {Math.round(hud.y).toLocaleString("en-US")} px
            {um ? ` · ${((hud.x * um) / 1000).toFixed(2)}, ${((hud.y * um) / 1000).toFixed(2)} mm` : ""}
          </span>
        )}
      </div>
      <canvas className="minimap" ref={mini} width={168} height={120} onPointerDown={onMini} onPointerMove={onMini} aria-label="Overview minimap: click to move the view" />
      {hover && renderTooltip && (
        <div className="viewer-tooltip" style={{ left: Math.min(hover.px + 14, size.current.w - 200), top: Math.min(hover.py + 14, size.current.h - 120) }}>
          {renderTooltip(hover.index)}
        </div>
      )}
    </div>
  );
}

function ToolBtn({ icon, label, onClick }: { icon: Parameters<typeof Icon>[0]["name"]; label: string; onClick: () => void }) {
  return (
    <button type="button" className="btn btn-ghost btn-sm icon-btn" aria-label={label} title={label} onClick={onClick}>
      <Icon name={icon} size={16} />
    </button>
  );
}
