import { useEffect, useMemo, useState } from "react";
import { stageOf, useStore } from "../app/store";
import { Icon } from "../components/icons";
import { PatchInspector, PatchTooltip } from "../components/patch";
import { Badge, Callout, Card, Empty, Explain, PageHead, Segmented, Slider, Toggle } from "../components/ui";
import { SlideViewer } from "../components/viewer";
import { urls } from "../lib/api";
import { fmtInt, fmtNum } from "../lib/format";
import { probabilityOverlay, tissueOverlay } from "../lib/overlays";

export function HeatmapPage() {
  const { analysis, slide, tiles } = useStore();
  const hm = stageOf(analysis, "heatmap");
  const modelThr = analysis?.model?.threshold ?? 0.5;
  const [opacity, setOpacity] = useState(0.75);
  const [thr, setThr] = useState(modelThr);
  const [onlyAbove, setOnlyAbove] = useState(false);
  const [showRejected, setShowRejected] = useState(true);
  const [layout, setLayout] = useState<"overlay" | "side">("overlay");
  const [sel, setSel] = useState<number | null>(null);
  useEffect(() => setThr(modelThr), [modelThr]);
  const t = tiles ?? [];
  const scored = t.filter((x) => x.prob !== null);
  const overlays = useMemo(() => {
    if (!slide || !analysis) return [];
    const out = [tissueOverlay(analysis.id, 0.08), probabilityOverlay(t, slide, opacity, onlyAbove ? thr : null)];
    if (!showRejected) out[1] = { ...out[1], items: (out[1] as any).items.filter((i: any) => !i.hatch) } as any;
    return out;
  }, [slide, analysis, t, opacity, thr, onlyAbove, showRejected]);

  const head = (
    <PageHead
      eyebrow="Artificial intelligence"
      title="Probability heatmap"
      lede={
        <Explain
          simple="Each scored patch is coloured by the model-predicted tumour probability: brighter yellow means a higher model score. It shows where the model's scores are higher — it is not a medical diagnosis."
          technical="Patch-resolution raster: one colour per 256 px patch (≈128 µm). Viridis encodes P(tumour) from 0 to 1. There is no pixel-level segmentation; unscored tissue, QC-rejected patches and background are drawn distinctly so they are never read as negative predictions."
        />
      }
    />
  );
  if (!analysis || !slide || analysis.slide.id !== slide.id)
    return (
      <>
        {head}
        <Card>
          <Empty icon="heat" title="No analysis yet" action={<a className="btn btn-primary" href="#/new">Start analysis</a>}>The heatmap is built from model scores on QC-passed patches.</Empty>
        </Card>
      </>
    );
  if (!scored.length)
    return (
      <>
        {head}
        <Card>
          <Empty icon="heat" title="No model probabilities for this run" action={<a className="btn" href="#/inference">Model setup</a>}>
            {hm?.message || "Inference did not run."} {analysis.notices.find((n) => n.includes("model")) ?? ""} The viewer and QC overlays remain available in the Slide Explorer.
          </Empty>
        </Card>
      </>
    );

  const above = scored.filter((x) => (x.prob ?? 0) >= thr).length;
  return (
    <>
      {head}
      <div className="stack-lg">
        <Callout tone="warning" title="Research inference output">
          A probability map is not a medical diagnosis.{" "}
          {analysis.model?.is_real
            ? "The model was trained on 12 CAMELYON16 lymph-node slides; scores on other tissue or scanners are not validated."
            : `This run used a model with provenance "${analysis.model?.provenance ?? "unknown"}", not the CAMELYON16 model: its scores have no pathological meaning and only exercise the code path.`}
          {analysis.tiling.capped && ` Only ${fmtInt(analysis.tiling.sampled)} of ${fmtInt(analysis.tiling.available)} tissue patches were analysed.`}
        </Callout>
        <div className="workspace">
          {layout === "overlay" ? (
            <SlideViewer
              slide={slide}
              overlays={overlays}
              selected={sel}
              onSelect={setSel}
              label="Slide with model probability overlay"
              renderTooltip={(i) => (t[i] ? <PatchTooltip tile={t[i]} threshold={thr} /> : null)}
            />
          ) : (
            <div className="grid cols-2">
              <Card title="Original" flush>
                <img src={urls.thumbnail(slide.id, 1200)} alt="Original slide overview" style={{ width: "100%", display: "block" }} />
              </Card>
              <Card title="Model probability" flush>
                <img src={urls.image(analysis.id, "heatmap")} alt="Heatmap overview" style={{ width: "100%", display: "block" }} />
              </Card>
            </div>
          )}
          <div className="panel-stack">
            <Card title="Display">
              <div className="stack">
                <Segmented label="Layout" value={layout} onChange={setLayout} options={[{ id: "overlay", label: "Overlay" }, { id: "side", label: "Side by side" }]} />
                <Slider label="Overlay opacity" value={opacity} min={0} max={1} step={0.05} onChange={setOpacity} format={(v) => `${Math.round(v * 100)}%`} />
                <Slider label="Score threshold" value={thr} min={0} max={1} step={0.005} onChange={setThr} format={(v) => v.toFixed(3)} hint={`Model default ${fmtNum(modelThr, 3)} (${analysis.model?.threshold_source ?? "default"})`} />
                <Toggle label="Colour only patches at or above the threshold" checked={onlyAbove} onChange={setOnlyAbove} />
                <Toggle label="Show QC-rejected patches (hatched)" checked={showRejected} onChange={setShowRejected} />
                <div className="row">
                  <Badge tone="warning">{fmtInt(above)} of {fmtInt(scored.length)} scored ≥ {thr.toFixed(3)}</Badge>
                </div>
                <a className="btn btn-sm" href={urls.image(analysis.id, "heatmap")} download={`heatmap_${analysis.id}.png`}>
                  <Icon name="download" size={15} /> Export overview PNG
                </a>
              </div>
            </Card>
            <Card title="Legend">
              <div className="stack" style={{ gap: 8 }}>
                <div className="legend-bar" aria-hidden="true" />
                <div className="row between faint" style={{ fontSize: 11 }}>
                  <span>0 · lower model score</span>
                  <span>higher model score · 1</span>
                </div>
                <div className="legend-row"><span className="swatch" style={{ background: "transparent", borderColor: "#94a3b8" }} /> QC-passed but not scored / below threshold</div>
                <div className="legend-row"><span className="swatch swatch-hatch" /> Rejected by quality control (not scored)</div>
                <div className="legend-row"><span className="swatch" style={{ background: "rgba(34,211,238,.35)" }} /> Tissue not in the analysed sample</div>
                <div className="legend-row"><span className="swatch" style={{ background: "#f8f8f6" }} /> Background glass (not analysed)</div>
              </div>
            </Card>
            {sel !== null && t[sel] && (
              <Card title="Selected patch" action={<button className="btn btn-ghost btn-sm" onClick={() => setSel(null)}>Clear</button>}>
                <PatchInspector aid={analysis.id} tile={t[sel]} index={sel} slide={slide} threshold={thr} />
              </Card>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
