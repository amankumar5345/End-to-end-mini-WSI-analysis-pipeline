import { useEffect, useMemo, useState } from "react";
import { stageOf, useStore } from "../app/store";
import { HBars, Histogram } from "../components/charts";
import { PatchGallery } from "../components/gallery";
import { PatchInspector } from "../components/patch";
import { Badge, Button, Callout, Card, DataTable, Explain, Metric, NeedsAnalysis, PageHead, Select, Skeleton, Slider, Tabs } from "../components/ui";
import { api, type Thresholds, type Tile } from "../lib/api";
import { fmtInt, fmtNum, fmtPct, REASON_LABELS } from "../lib/format";
import { useResults } from "../lib/hooks";

const METRICS: { key: keyof Tile; label: string; thr: keyof Thresholds; side: "min" | "max"; log?: boolean; what: string }[] = [
  { key: "lap_var", label: "Laplacian variance", thr: "lap_var_min", side: "min", log: true, what: "Sharpness: edges make it large; blur makes it small." },
  { key: "tenengrad", label: "Tenengrad", thr: "tenengrad_min", side: "min", log: true, what: "Mean squared gradient (Sobel). Also falls with low contrast, not only blur." },
  { key: "fft_hf_ratio", label: "FFT high-frequency ratio", thr: "fft_hf_ratio_min", side: "min", what: "Share of image energy in fine detail." },
  { key: "gray_std", label: "Grey-level contrast", thr: "gray_std_min", side: "min", what: "Standard deviation of grey values; faint or empty patches are low." },
  { key: "ink_fraction", label: "Ink fraction", thr: "max_ink_fraction", side: "max", what: "Share of blue/green/black marker-like pixels (HSV heuristic)." },
  { key: "fold_fraction", label: "Fold fraction", thr: "max_fold_fraction", side: "max", what: "Share of very dark, saturated pixels typical of folded tissue (heuristic)." },
];

const SHORT: Record<string, string> = {
  blur_laplacian: "blur",
  blur_tenengrad: "blur",
  blur_fft: "blur",
  low_contrast: "contrast",
  ink: "ink",
  fold: "fold",
  low_tissue: "tissue",
};

export function QcPage() {
  const { analysis, slide, tiles } = useStore();
  const st = stageOf(analysis, "qc");
  const results = useResults();
  const [metric, setMetric] = useState<string>("lap_var");
  const [filter, setFilter] = useState<string>("rejected");
  const [sel, setSel] = useState<number | null>(null);
  const [thr, setThr] = useState<Thresholds | null>(null);
  const [explore, setExplore] = useState<any>(null);

  useEffect(() => {
    if (analysis?.thresholds) setThr(analysis.thresholds);
    setExplore(null);
  }, [analysis?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const changed = thr && analysis && JSON.stringify(thr) !== JSON.stringify(analysis.thresholds);
  useEffect(() => {
    if (!analysis || !thr || !changed || st?.status !== "completed") {
      setExplore(null);
      return;
    }
    const h = setTimeout(() => api.exploreQc(analysis.id, thr).then(setExplore).catch(() => setExplore(null)), 250);
    return () => clearTimeout(h);
  }, [thr, analysis, changed, st?.status]);

  const t = tiles ?? [];
  const items = useMemo(() => {
    const xs = t.map((tile, index) => ({ tile, index }));
    if (filter === "all") return xs;
    if (filter === "passed") return xs.filter((x) => x.tile.passed);
    if (filter === "rejected") return xs.filter((x) => !x.tile.passed);
    return xs.filter((x) => x.tile.reasons.split("|").includes(filter));
  }, [t, filter]);

  const head = (
    <PageHead
      eyebrow="Image processing"
      title="Quality control"
      lede={
        <Explain
          simple="Some image regions may be blurry, folded, marked with ink or too faint to analyze reliably. Quality checks identify these regions before they reach the AI model."
          technical="wsipipe.qc.metrics computes six cheap per-patch measurements and compares them with fixed thresholds (configs/default.yaml). They are heuristics chosen on sample slides and have not been validated against hand labels."
        />
      }
    />
  );
  if (!analysis || !slide || analysis.slide.id !== slide.id || !st || st.status === "pending" || st.status === "running")
    return (
      <>
        {head}
        {st?.status === "running" ? (
          <Card>
            <Skeleton h={180} />
          </Card>
        ) : (
          <NeedsAnalysis what="Quality control" />
        )}
      </>
    );
  if (st.status === "skipped")
    return (
      <>
        {head}
        <Callout tone="warning">{st.message}</Callout>
      </>
    );

  const m = st.metrics;
  const reasons = Object.entries(m.reason_counts ?? {}) as [string, number][];
  const mdef = METRICS.find((x) => x.key === metric)!;
  const survey: any[] = results.data?.survey?.rows ?? [];

  return (
    <>
      {head}
      <div className="stack-lg">
        <div className="grid cols-4">
          <Metric index={0} label="Patches checked" value={t.length || (m.passed ?? 0) + (m.rejected ?? 0)} term="Quality control" />
          <Metric index={1} label="Passed" value={m.passed} tone="success" />
          <Metric index={2} label="Rejected" value={m.rejected} tone={m.rejected ? "warning" : undefined} />
          <Metric index={3} label="Pass rate" value={m.pass_rate} format={(n) => fmtPct(n)} />
        </div>
        <div className="grid cols-3" style={{ alignItems: "start" }}>
          <Card title="Rejection reasons" sub="A patch can fail several checks">
            <HBars
              ariaLabel="Rejection reasons"
              rows={reasons.map(([k, v]) => ({ label: REASON_LABELS[k] ?? k, value: v, color: k.startsWith("blur") ? "var(--error)" : k === "ink" ? "#d97706" : k === "fold" ? "#a855f7" : "#64748b" }))}
              max={Math.max(1, t.length)}
              format={(v) => fmtInt(v)}
            />
          </Card>
          <Card className="span-2" title="Metric distributions" sub="Red bars fall on the rejected side of the threshold">
            <Tabs label="QC metric" value={metric} onChange={setMetric} tabs={METRICS.map((x) => ({ id: x.key as string, label: x.label }))} />
            <div className="tab-panel" key={metric}>
              <p className="muted" style={{ fontSize: 13, marginBottom: 8 }}>{mdef.what}</p>
              {tiles === null ? (
                <Skeleton h={150} />
              ) : (
                <Histogram label={mdef.label} values={t.map((x) => x[mdef.key] as number).filter((v) => v !== null)} threshold={thr?.[mdef.thr]} thresholdSide={mdef.side} log={mdef.log} />
              )}
              <p className="faint" style={{ fontSize: 12 }}>
                Threshold {mdef.side === "min" ? "≥" : "≤"} <span className="num">{fmtNum(thr?.[mdef.thr], 4)}</span> to pass
              </p>
            </div>
          </Card>
        </div>

        <Card title="Explore thresholds" sub="See how many patches would pass with different settings" action={changed ? <Button size="sm" variant="ghost" icon="reset" onClick={() => setThr(analysis.thresholds)}>Reset</Button> : undefined}>
          {thr && (
            <div className="grid cols-3" style={{ gap: 18 }}>
              <Slider label="Min Laplacian variance" value={thr.lap_var_min} min={0} max={2000} step={10} onChange={(v) => setThr({ ...thr, lap_var_min: v })} />
              <Slider label="Min Tenengrad" value={thr.tenengrad_min} min={0} max={5000} step={10} onChange={(v) => setThr({ ...thr, tenengrad_min: v })} />
              <Slider label="Min FFT HF ratio" value={thr.fft_hf_ratio_min} min={0} max={0.05} step={0.001} onChange={(v) => setThr({ ...thr, fft_hf_ratio_min: v })} format={(v) => v.toFixed(3)} />
              <Slider label="Min grey std" value={thr.gray_std_min} min={0} max={60} step={1} onChange={(v) => setThr({ ...thr, gray_std_min: v })} />
              <Slider label="Max ink fraction" value={thr.max_ink_fraction} min={0} max={0.5} step={0.01} onChange={(v) => setThr({ ...thr, max_ink_fraction: v })} format={(v) => fmtPct(v, 0)} />
              <Slider label="Max fold fraction" value={thr.max_fold_fraction} min={0} max={1} step={0.01} onChange={(v) => setThr({ ...thr, max_fold_fraction: v })} format={(v) => fmtPct(v, 0)} />
            </div>
          )}
          <div className="row mt-4" style={{ gap: 12 }}>
            <Badge>Saved run: {fmtPct(m.pass_rate)} pass</Badge>
            {explore ? <Badge tone="teal">Exploration: {fmtPct(explore.pass_rate)} pass ({fmtInt(explore.pass_count)} patches)</Badge> : <span className="faint" style={{ fontSize: 12 }}>Move a slider to explore.</span>}
          </div>
          <p className="faint mt-2" style={{ fontSize: 12 }}>
            Exploration recomputes pass/fail from stored measurements only; it does not change this run, its model scores or the project's defaults. Thresholds should not be loosened just to make a slide look better.
          </p>
        </Card>

        <div className="grid cols-2" style={{ alignItems: "start" }}>
          <Card
            title="Patch gallery"
            sub={`${fmtInt(items.length)} shown`}
            action={
              <div style={{ width: 200 }}>
                <Select
                  label={<span className="sr-only">Filter</span>}
                  value={filter}
                  onChange={(v) => setFilter(v)}
                  options={[
                    { id: "rejected", label: "Rejected" },
                    { id: "passed", label: "Passed" },
                    { id: "all", label: "All patches" },
                    ...Object.keys(REASON_LABELS).map((k) => ({ id: k, label: `Reason: ${REASON_LABELS[k]}` })),
                  ]}
                />
              </div>
            }
          >
            {tiles === null ? <Skeleton h={420} /> : <PatchGallery aid={analysis.id} items={items} selected={sel} onSelect={setSel} height={420} tag={(x) => (x.passed ? "pass" : SHORT[x.reasons.split("|")[0]] ?? "reject")} />}
          </Card>
          <Card title="Patch inspection">
            {sel !== null && t[sel] ? <PatchInspector aid={analysis.id} tile={t[sel]} index={sel} slide={slide} /> : <p className="faint">Select a patch to see every QC measurement.</p>}
          </Card>
        </div>

        {survey.length > 0 && (
          <Card title="Scanner differences: the six-slide survey" sub="Previously reported · results/survey_summary.csv · 300-patch samples (33 for the small region)">
            <DataTable<any>
              caption="QC survey across sample slides"
              rows={survey}
              columns={[
                { key: "slide", label: "Slide", render: (r) => <span className="mono">{r.slide}</span> },
                { key: "mpp", label: "µm/px", align: "right", render: (r) => fmtNum(r.mpp_x, 3) },
                { key: "tissue", label: "Tissue", align: "right", render: (r) => fmtPct(r.tissue_fraction), sort: (r) => r.tissue_fraction },
                { key: "pass", label: "QC pass", align: "right", render: (r) => fmtPct(r.qc_pass_rate), sort: (r) => r.qc_pass_rate },
                { key: "blur", label: "Blur", align: "right", render: (r) => fmtPct(r.pct_blurred) },
                { key: "lc", label: "Low contrast", align: "right", render: (r) => fmtPct(r.pct_low_contrast) },
              ]}
            />
            <div className="mt-4">
              <Callout tone="info" title="Why JP2K-33003-1 fails so often">
                Its tissue is very faint (mean LAB a* ≈ 4 vs 18–32 on the other slides, as reported in docs/experiments.md). Tenengrad is a squared-gradient measure and the grey-level check measures contrast directly, so faint patches are likely flagged as blurred or low-contrast even when they are in focus (44% were flagged low-contrast). A second, separate cause was an implementation bug: 40× slides without a 2× pyramid level were tiled at 40× instead of 20×. That bug is fixed (patches are now resampled to 0.5 µm/px), but the survey numbers above predate the fix and were not re-run here because the slide is not bundled. Thresholds were deliberately not loosened.
              </Callout>
            </div>
          </Card>
        )}
      </div>
    </>
  );
}
