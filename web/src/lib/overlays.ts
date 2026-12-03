import type { Overlay, RectItem } from "../components/viewer";
import { urls, type SlideMeta, type Tile } from "./api";
import { rgb, viridis } from "./format";

export const extentOf = (t: Tile, slide: SlideMeta) => (t.read_size || t.size) * (slide.levels[t.level]?.downsample ?? 1);

export function tissueOverlay(aid: string, opacity: number): Overlay {
  return { type: "mask", id: "tissue", url: urls.image(aid, "tissue_mask"), color: [34, 211, 238], opacity };
}

export function rects(
  id: string,
  tiles: Tile[],
  slide: SlideMeta,
  opacity: number,
  pick: (t: Tile) => Partial<RectItem> | null,
): Overlay {
  const items: RectItem[] = [];
  tiles.forEach((t, index) => {
    const style = pick(t);
    if (style) items.push({ x: t.x, y: t.y, extent: extentOf(t, slide), index, ...style });
  });
  return { type: "rects", id, items, opacity };
}

export const gridOverlay = (tiles: Tile[], slide: SlideMeta, opacity: number) =>
  rects("grid", tiles, slide, opacity, () => ({ stroke: "rgba(34,211,238,0.95)" }));

export const qcPassedOverlay = (tiles: Tile[], slide: SlideMeta, opacity: number) =>
  rects("qc-pass", tiles, slide, opacity, (t) => (t.passed ? { fill: "rgba(34,197,94,0.35)", stroke: "rgba(34,197,94,0.95)" } : null));

export const qcRejectedOverlay = (tiles: Tile[], slide: SlideMeta, opacity: number) =>
  rects("qc-reject", tiles, slide, opacity, (t) => (!t.passed ? { fill: "rgba(239,68,68,0.28)", hatch: true, stroke: "rgba(239,68,68,0.95)" } : null));

/** Probability layer: only scored patches get a colour; rejected patches are hatched;
 * passed-but-unscored patches are outlined. Unprocessed tissue stays uncoloured. */
export const probabilityOverlay = (tiles: Tile[], slide: SlideMeta, opacity: number, threshold: number | null) =>
  rects("prob", tiles, slide, opacity, (t) => {
    if (t.prob !== null && t.prob !== undefined) {
      if (threshold !== null && t.prob < threshold) return { stroke: "rgba(148,163,184,0.5)" };
      return { fill: rgb(viridis(t.prob), 0.85) };
    }
    if (!t.passed) return { hatch: true };
    return { stroke: "rgba(148,163,184,0.9)" };
  });
