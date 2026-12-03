import { useMemo, useState, type ReactNode } from "react";
import { useStore } from "../app/store";
import { PatchInspector, PatchTooltip } from "../components/patch";
import { SlideViewer, type Overlay } from "../components/viewer";
import { Badge, Card, Empty, KV, PageHead, Slider, Toggle, Tooltip } from "../components/ui";
import { fmtBytes, fmtDims, fmtNum } from "../lib/format";
import { gridOverlay, probabilityOverlay, qcPassedOverlay, qcRejectedOverlay, tissueOverlay } from "../lib/overlays";
import { Icon } from "../components/icons";

type LayerKey = "tissue" | "grid" | "pass" | "reject" | "prob";

export function ExplorerPage() {
  const { slide, analysis, tiles } = useStore();
  const [layers, setLayers] = useState<Record<LayerKey, { on: boolean; opacity: number }>>({
    tissue: { on: false, opacity: 0.35 },
    grid: { on: false, opacity: 0.9 },
    pass: { on: false, opacity: 0.8 },
    reject: { on: true, opacity: 0.8 },
    prob: { on: true, opacity: 0.85 },
  });
  const [sel, setSel] = useState<number | null>(null);
  const ready = !!(analysis && slide && analysis.slide.id === slide.id);
  const t = ready ? tiles ?? [] : [];
  const hasProb = t.some((x) => x.prob !== null);
  const hasMask = ready && analysis!.stages.find((s) => s.key === "tissue")?.status === "completed";

  const overlays = useMemo<Overlay[]>(() => {
    if (!slide) return [];
    const out: Overlay[] = [];
    const L = layers;
    if (hasMask && L.tissue.on) out.push(tissueOverlay(analysis!.id, L.tissue.opacity));
    if (t.length && L.grid.on) out.push(gridOverlay(t, slide, L.grid.opacity));
    if (t.length && L.pass.on) out.push(qcPassedOverlay(t, slide, L.pass.opacity));
    if (t.length && L.reject.on) out.push(qcRejectedOverlay(t, slide, L.reject.opacity));
    if (hasProb && L.prob.on) out.push(probabilityOverlay(t, slide, L.prob.opacity, null));
    return out;
  }, [slide, analysis, t, layers, hasMask, hasProb]);

  if (!slide)
    return (
      <>
        <PageHead eyebrow="Workspace" title="Slide explorer" />
        <Card>
          <Empty icon="microscope" title="No slide open" action={<a className="btn btn-primary" href="#/new">Choose a slide</a>}>
            Open the bundled sample or upload a slide to inspect it at full resolution.
          </Empty>
        </Card>
      </>
    );

  const layerRow = (key: LayerKey, label: string, swatch: ReactNode, available: boolean, why: string) => (
    <div className="stack" style={{ gap: 6 }} key={key}>
      <div className="row between">
        <Toggle
          label={
            <span className="row" style={{ gap: 6 }}>
              {swatch}
              {label}
            </span>
          }
          checked={available && layers[key].on}
          disabled={!available}
          onChange={(v) => setLayers((l) => ({ ...l, [key]: { ...l[key], on: v } }))}
        />
        {!available && (
          <Tooltip content={why}>
            <span className="faint" style={{ fontSize: 11 }}>unavailable</span>
          </Tooltip>
        )}
      </div>
      {available && layers[key].on && (
        <Slider label="Opacity" value={layers[key].opacity} min={0} max={1} step={0.05} onChange={(v) => setLayers((l) => ({ ...l, [key]: { ...l[key], opacity: v } }))} format={(v) => `${Math.round(v * 100)}%`} />
      )}
    </div>
  );
  const noRun = "Run an analysis on this slide first.";

  return (
    <>
      <PageHead
        eyebrow="Workspace"
        title={slide.name}
        lede={<span className="muted">Scroll or pinch to zoom, drag to pan, double-click to zoom in. Only the visible region is streamed from the slide pyramid.</span>}
        actions={!ready ? <a className="btn btn-primary" href="#/new"><Icon name="play" size={16} /> Analyse this slide</a> : undefined}
      />
      <div className="workspace">
        <SlideViewer
          slide={slide}
          overlays={overlays}
          selected={sel}
          onSelect={setSel}
          label={`Whole slide image ${slide.name}`}
          renderTooltip={(i) => (t[i] ? <PatchTooltip tile={t[i]} threshold={analysis?.model?.threshold ?? null} /> : null)}
        />
        <div className="panel-stack">
          <Card title="Layers" sub="Toggle overlays independently">
            <div className="stack">
              {layerRow("tissue", "Tissue mask", <span className="swatch" style={{ background: "#22d3ee" }} />, !!hasMask, noRun)}
              {layerRow("grid", "Extracted patches", <span className="swatch" style={{ borderColor: "#22d3ee" }} />, t.length > 0, noRun)}
              {layerRow("pass", "QC-passed patches", <span className="swatch" style={{ background: "rgba(34,197,94,.5)" }} />, t.length > 0, noRun)}
              {layerRow("reject", "QC-rejected patches", <span className="swatch swatch-hatch" />, t.length > 0, noRun)}
              {layerRow("prob", "Model probability", <span className="swatch" style={{ background: "linear-gradient(90deg,#440154,#21918c,#fde725)" }} />, hasProb, "No model scores: the real CAMELYON16 model is not installed or inference was skipped.")}
              <div className="row between">
                <Toggle label="Ground-truth annotations" checked={false} disabled onChange={() => undefined} />
                <Tooltip content="OpenSlide sample slides have no expert annotations. CAMELYON16 XML annotations are used only during training.">
                  <span className="faint" style={{ fontSize: 11 }}>none for this slide</span>
                </Tooltip>
              </div>
            </div>
          </Card>
          {sel !== null && t[sel] && ready && (
            <Card title="Selected patch" action={<button className="btn btn-ghost btn-sm" onClick={() => setSel(null)}>Clear</button>}>
              <PatchInspector aid={analysis!.id} tile={t[sel]} index={sel} slide={slide} threshold={analysis?.model?.threshold ?? null} />
            </Card>
          )}
          <Card title="Slide information">
            <KV
              items={[
                ["Dimensions", fmtDims(slide.width, slide.height)],
                ["Megapixels", fmtNum(slide.megapixels, 1)],
                ["Vendor", slide.vendor ?? "—"],
                ["µm / pixel", slide.mpp ? fmtNum(slide.mpp, 4) : "—"],
                ["Objective", slide.objective_power ? `${slide.objective_power}×` : "—"],
                ["File", fmtBytes(slide.size_bytes)],
              ]}
            />
            <div className="mt-4">
              <div className="faint" style={{ fontSize: 12, marginBottom: 6 }}>Pyramid levels</div>
              <div className="stack" style={{ gap: 4 }}>
                {slide.levels.map((l, i) => (
                  <div key={i} className="row between num" style={{ fontSize: 12 }}>
                    <span>L{i} · ×{fmtNum(l.downsample, 2)}</span>
                    <span className="muted">{fmtDims(l.width, l.height)}</span>
                  </div>
                ))}
              </div>
            </div>
            {ready && analysis!.tiling.capped && (
              <div className="mt-4">
                <Badge tone="warning">Sampled: {analysis!.tiling.sampled} of {analysis!.tiling.available} patches</Badge>
              </div>
            )}
          </Card>
        </div>
      </div>
    </>
  );
}
