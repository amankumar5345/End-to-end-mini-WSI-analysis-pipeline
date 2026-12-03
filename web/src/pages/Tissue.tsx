import { useEffect, useState } from "react";
import { stageOf, useStore } from "../app/store";
import { Icon } from "../components/icons";
import { Badge, Button, Callout, Card, CompareSlider, Explain, Metric, NeedsAnalysis, PageHead, Segmented, Select, Slider, Tabs } from "../components/ui";
import { urls } from "../lib/api";
import { fmtNum, fmtPct } from "../lib/format";

const TECHNIQUES = [
  {
    title: "HSV colour representation",
    simple: "Stained tissue is colourful; glass is almost grey-white. Converting to hue–saturation–value makes 'how colourful' a single number per pixel.",
    technical: "OpenCV RGB→HSV; the saturation channel (or inverted value, or max of both) is the detection signal. Slides whose max saturation is below sat_min=8 are treated as blank.",
  },
  {
    title: "Otsu thresholding",
    simple: "The computer picks the cut-off between 'tissue' and 'background' automatically, where the two groups of pixels separate best.",
    technical: "Otsu's method maximises between-class variance of the 8-bit signal histogram; a manual threshold can be used instead.",
  },
  {
    title: "Morphological operations",
    simple: "Small gaps are closed, specks are removed and holes inside tissue are filled, giving clean outlines.",
    technical: "Elliptical kernel closing then opening, scipy binary_fill_holes, connected components < min_object_px removed; masks below 0.5% coverage are set empty.",
  },
];

export function TissuePage() {
  const { analysis, slide, startAnalysis, running, explain, system } = useStore();
  const st = stageOf(analysis, "tissue");
  const [view, setView] = useState<"compare" | "mask" | "signal">("compare");
  const cfg = analysis?.tissue.config ?? system?.pipeline_defaults.tissue ?? {};
  const [params, setParams] = useState({
    channel: (cfg.channel as string) ?? "saturation",
    threshold_mode: (cfg.threshold_mode as string) ?? "otsu",
    manual_threshold: (cfg.manual_threshold as number) || 20,
    morph_kernel: (cfg.morph_kernel as number) ?? 7,
    min_object_px: (cfg.min_object_px as number) ?? 200,
  });
  useEffect(() => {
    if (analysis?.tissue.config) {
      const c = analysis.tissue.config;
      setParams({ channel: c.channel, threshold_mode: c.threshold_mode, manual_threshold: c.manual_threshold || 20, morph_kernel: c.morph_kernel, min_object_px: c.min_object_px });
    }
  }, [analysis?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const head = (
    <PageHead
      eyebrow="Image processing"
      title="Tissue detection"
      lede={
        <Explain
          simple="A microscope slide contains both tissue and empty background. This step identifies the areas containing biological material so the computer does not waste time analyzing empty regions."
          technical="wsipipe.tissue.detect: HSV → Otsu (or manual) threshold → close/open → fill holes → small-object removal on a ≤1024 px thumbnail; the mask maps back to level-0 coordinates via per-axis scale factors."
        />
      }
    />
  );
  if (!analysis || !slide || analysis.slide.id !== slide.id || !st || st.status === "pending")
    return (
      <>
        {head}
        <NeedsAnalysis what="The tissue mask" />
      </>
    );
  const done = st.status === "completed";
  const frac = analysis.tissue.fraction ?? 0;
  const empty = done && frac === 0;
  const req = analysis.request;

  return (
    <>
      {head}
      <div className="stack-lg">
        <div className="grid cols-4">
          <Metric index={0} label="Tissue coverage" value={done ? frac : null} format={(n) => fmtPct(n)} tone="teal" term="Tissue mask" />
          <Metric index={1} label="Background" value={done ? 1 - frac : null} format={(n) => fmtPct(n)} foot="empty glass, not analysed" />
          <Metric index={2} label="Tissue regions" value={analysis.tissue.regions ?? null} foot="connected components" />
          <Metric index={3} label="Otsu threshold" text={analysis.tissue.config?.threshold_mode === "manual" ? `${analysis.tissue.config.manual_threshold} (manual)` : fmtNum(analysis.tissue.otsu_threshold, 0)} foot={`on the ${analysis.tissue.config?.channel ?? "saturation"} channel (0–255)`} />
        </div>
        {empty && (
          <Callout tone="warning" title="No tissue detected">
            The slide looks blank or very faint at these settings. Try the "max of S and inverted V" channel or a lower manual threshold below. If the slide is genuinely blank, no patches are produced and later steps are skipped.
          </Callout>
        )}
        <div className="grid cols-3" style={{ alignItems: "start" }}>
          <Card className="span-2" title="Mask" sub={`Mask ${analysis.tissue.mask_shape ? `${analysis.tissue.mask_shape[1]} × ${analysis.tissue.mask_shape[0]}` : "—"} px (w × h); each mask pixel covers ${fmtNum(analysis.tissue.scale_x, 1)} slide pixels`}>
            <Tabs
              label="Tissue views"
              value={view}
              onChange={setView}
              tabs={[
                { id: "compare", label: "Before / after" },
                { id: "mask", label: "Binary mask" },
                { id: "signal", label: "Detection signal" },
              ]}
            />
            <div className="tab-panel" key={view} style={{ maxWidth: 520, margin: "0 auto" }}>
              {view === "compare" && <CompareSlider before={urls.image(analysis.id, "tissue_thumbnail")} after={urls.image(analysis.id, "tissue_overlay")} beforeLabel="Original" afterLabel="Tissue overlay" alt="Tissue detection" />}
              {view === "mask" && <img src={urls.image(analysis.id, "tissue_mask")} alt="Binary tissue mask: white is tissue" style={{ width: "100%", borderRadius: 8, border: "1px solid var(--border)", imageRendering: "pixelated" }} />}
              {view === "signal" && (
                <>
                  <img src={urls.image(analysis.id, "tissue_signal")} alt="Detection signal channel" style={{ width: "100%", borderRadius: 8, border: "1px solid var(--border)" }} />
                  <p className="faint mt-2" style={{ fontSize: 12 }}>Brighter = stronger tissue signal. The threshold splits this image into tissue and background.</p>
                </>
              )}
            </div>
          </Card>
          <Card title="Detection settings" sub="Applying re-runs tissue detection and every later stage">
            <div className="stack">
              <div className="field">
                <span className="field-label">Signal channel</span>
                <Segmented
                  label="Signal channel"
                  value={params.channel}
                  onChange={(v) => setParams((p) => ({ ...p, channel: v }))}
                  options={[
                    { id: "saturation", label: "Saturation" },
                    { id: "value", label: "Darkness" },
                    { id: "max_sv", label: "Max" },
                  ]}
                />
              </div>
              <Select label="Threshold" value={params.threshold_mode} onChange={(v) => setParams((p) => ({ ...p, threshold_mode: v }))} options={[{ id: "otsu", label: "Automatic (Otsu)" }, { id: "manual", label: "Manual" }]} />
              {params.threshold_mode === "manual" && <Slider label="Manual threshold" value={params.manual_threshold} min={1} max={120} step={1} onChange={(v) => setParams((p) => ({ ...p, manual_threshold: v }))} />}
              <Slider label="Morphology kernel" value={params.morph_kernel} min={1} max={21} step={2} onChange={(v) => setParams((p) => ({ ...p, morph_kernel: v }))} format={(v) => `${v} px`} />
              <Slider label="Minimum object size" value={params.min_object_px} min={0} max={2000} step={50} onChange={(v) => setParams((p) => ({ ...p, min_object_px: v }))} format={(v) => `${v} px`} />
              <Button
                variant="primary"
                icon="reset"
                disabled={running}
                onClick={() =>
                  startAnalysis({ max_tiles: req.max_tiles, stain_method: req.stain_method, model_key: req.model_key, run_inference: req.run_inference, tta: req.tta, tissue: params })
                }
              >
                Apply &amp; re-run
              </Button>
              <p className="faint" style={{ fontSize: 12 }}>Defaults come from configs/default.yaml. Changing them changes which patches exist downstream.</p>
            </div>
          </Card>
        </div>
        <div className="grid cols-3">
          {TECHNIQUES.map((t, i) => (
            <Card key={t.title} index={i} title={t.title} action={<Badge>{["Step 1", "Step 2", "Step 3"][i]}</Badge>}>
              <p className="muted" style={{ fontSize: 13 }}>{explain === "simple" ? t.simple : t.technical}</p>
              <details className="disclosure mt-4">
                <summary>
                  <Icon name="chevronRight" size={14} /> {explain === "simple" ? "Technical details" : "Simple explanation"}
                </summary>
                <div>{explain === "simple" ? t.technical : t.simple}</div>
              </details>
            </Card>
          ))}
        </div>
      </div>
    </>
  );
}
