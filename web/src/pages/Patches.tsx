import { useMemo, useState } from "react";
import { stageOf, useStore } from "../app/store";
import { PatchGallery } from "../components/gallery";
import { PatchInspector, PatchTooltip } from "../components/patch";
import { Callout, Card, Explain, Metric, NeedsAnalysis, PageHead, Segmented, Skeleton } from "../components/ui";
import { SlideViewer } from "../components/viewer";
import { fmtInt, fmtNum, fmtPct } from "../lib/format";
import { gridOverlay, tissueOverlay } from "../lib/overlays";

export function PatchesPage() {
  const { analysis, slide, tiles } = useStore();
  const [sel, setSel] = useState<number | null>(null);
  const [sort, setSort] = useState<"position" | "tissue">("position");
  const st = stageOf(analysis, "tiling");
  const items = useMemo(() => {
    const xs = (tiles ?? []).map((tile, index) => ({ tile, index }));
    if (sort === "tissue") xs.sort((a, b) => b.tile.tissue_fraction - a.tile.tissue_fraction);
    return xs;
  }, [tiles, sort]);

  const head = (
    <PageHead
      eyebrow="Image processing"
      title="Patch extraction"
      lede={
        <Explain
          simple="A whole slide image can contain billions of pixels. The pipeline divides the tissue into manageable small image regions called patches — like cutting a huge photograph into tiles a computer can inspect one at a time."
          technical="Coordinate-based patch extraction reads fixed-size image regions at the configured target magnification using OpenSlide's multi-resolution pyramid. Only coordinates are stored; pixels are read on demand."
        />
      }
    />
  );
  if (!analysis || !slide || analysis.slide.id !== slide.id || !st || st.status === "pending")
    return (
      <>
        {head}
        <NeedsAnalysis what="The patch grid" />
      </>
    );
  const tg = analysis.tiling;
  const t = tiles ?? [];
  return (
    <>
      {head}
      <div className="stack-lg">
        {tg.capped && (
          <Callout tone="warning" title="Only part of the slide was analysed">
            {fmtInt(tg.sampled)} of {fmtInt(tg.available)} tissue patches ({fmtPct((tg.sampled ?? 0) / Math.max(1, tg.available ?? 1))}) were selected by a seeded random sample (seed {tg.seed}). The remaining tissue was not analysed.
          </Callout>
        )}
        {tg.read_size && tg.read_size !== tg.tile_size && (
          <Callout tone="info">
            This slide has no pyramid level near {tg.target_mpp} µm/pixel, so each patch is read at {tg.read_size} px and resized to {tg.tile_size} px to keep the intended field of view.
          </Callout>
        )}
        <div className="grid cols-4">
          <Metric index={0} label="Patches extracted" value={tg.sampled ?? null} foot={tg.capped ? `of ${fmtInt(tg.available)} available` : "all tissue patches"} term="Patch" />
          <Metric index={1} label="Patch size" text={`${tg.tile_size ?? "—"} px`} foot={tg.read_size ? `read ${tg.read_size} px at level ${tg.level}` : undefined} />
          <Metric index={2} label="Resolution" text={`${fmtNum(tg.mpp, 3)} µm/px`} foot={`target ${tg.target_mpp} µm/px ≈ 20×`} term="Microns per pixel" />
          <Metric index={3} label="Minimum tissue" value={tg.tissue_threshold ?? null} format={(n) => fmtPct(n, 0)} foot="of each patch must be tissue" />
        </div>
        <div className="grid cols-2" style={{ alignItems: "start" }}>
          <Card title="Patch grid on the slide" sub="Cyan squares are extracted patches; click one to inspect it">
            <SlideViewer
              slide={slide}
              height={440}
              label="Slide with patch grid"
              overlays={[tissueOverlay(analysis.id, 0.18), gridOverlay(t, slide, 0.95)]}
              selected={sel}
              onSelect={setSel}
              renderTooltip={(i) => (t[i] ? <PatchTooltip tile={t[i]} /> : null)}
            />
          </Card>
          <Card
            title="Patch gallery"
            sub={`${fmtInt(t.length)} patches · virtualised`}
            action={<Segmented label="Sort patches" value={sort} onChange={setSort} options={[{ id: "position", label: "Position" }, { id: "tissue", label: "Most tissue" }]} />}
          >
            {tiles === null ? <Skeleton h={440} /> : <PatchGallery aid={analysis.id} items={items} selected={sel} onSelect={setSel} height={440} tag={(x) => fmtPct(x.tissue_fraction, 0)} />}
          </Card>
        </div>
        {sel !== null && t[sel] && (
          <Card title="Patch coordinate inspector" action={<button className="btn btn-ghost btn-sm" onClick={() => setSel(null)}>Close</button>}>
            <div style={{ maxWidth: 420 }}>
              <PatchInspector aid={analysis.id} tile={t[sel]} index={sel} slide={slide} />
            </div>
          </Card>
        )}
      </div>
    </>
  );
}
