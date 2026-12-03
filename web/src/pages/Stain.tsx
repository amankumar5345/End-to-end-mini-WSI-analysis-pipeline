import { useEffect, useMemo, useState } from "react";
import { stageOf, useStore } from "../app/store";
import { LineChart } from "../components/charts";
import { Badge, Callout, Card, CompareSlider, DataTable, ErrorState, Explain, NeedsAnalysis, PageHead, Segmented, Skeleton } from "../components/ui";
import { api, ApiError, urls } from "../lib/api";
import { fmtNum, fmtPct, fmtSeconds } from "../lib/format";

const METHODS = ["original", "reinhard", "macenko"] as const;
const COLORS = { original: "#94a3b8", reinhard: "#22d3ee", macenko: "#6366f1" };

export function StainPage() {
  const { analysis, slide, tiles } = useStore();
  const st = stageOf(analysis, "qc");
  const candidates = useMemo(() => (tiles ?? []).map((t, i) => ({ t, i })).filter((x) => x.t.passed).slice(0, 24), [tiles]);
  const [index, setIndex] = useState<number | null>(null);
  const [method, setMethod] = useState<"reinhard" | "macenko">("macenko");
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [channel, setChannel] = useState<"a" | "b" | "L">("a");

  useEffect(() => {
    if (index === null && candidates.length) setIndex(candidates[0].i);
  }, [candidates, index]);
  useEffect(() => {
    if (!analysis || index === null) return;
    setData(null);
    setErr(null);
    api.stain(analysis.id, index).then(setData).catch(setErr);
  }, [analysis, index]);

  const head = (
    <PageHead
      eyebrow="Image processing"
      title="Stain normalization lab"
      lede={
        <Explain
          simple="Tissue samples can look different because laboratories use different staining and scanning processes. Stain normalization attempts to reduce these color differences so that images are more consistent."
          technical="Reinhard matches per-channel LAB mean and standard deviation to a reference image. Macenko estimates haematoxylin and eosin optical-density vectors (eigen-decomposition + angular percentiles) and rescales stain concentrations to the reference's 99th percentile."
        />
      }
    />
  );
  if (!analysis || !slide || analysis.slide.id !== slide.id || !st || st.status !== "completed")
    return (
      <>
        {head}
        <NeedsAnalysis what="The stain comparison (it uses real QC-passed patches)" />
      </>
    );
  if (!candidates.length)
    return (
      <>
        {head}
        <Callout tone="warning">No QC-passed patches are available to normalise.</Callout>
      </>
    );

  return (
    <>
      {head}
      <div className="stack-lg">
        <Card title="Choose a patch" sub="First 24 QC-passed patches of this run">
          <div className="row" style={{ gap: 6 }}>
            {candidates.map(({ i }) => (
              <button key={i} type="button" className="patch" style={{ width: 56, height: 56 }} aria-pressed={index === i} aria-label={`Use patch ${i}`} onClick={() => setIndex(i)}>
                <img src={urls.patch(analysis.id, i)} alt="" loading="lazy" />
              </button>
            ))}
          </div>
        </Card>
        {err && <ErrorState error={err} />}
        {!data && !err && (
          <div className="grid cols-3">
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} h={280} />
            ))}
          </div>
        )}
        {data && (
          <>
            <div className="grid cols-3">
              {METHODS.map((m, i) => {
                const p = data.panels[m];
                return (
                  <Card key={m} index={i} title={m === "original" ? "Original patch" : m === "reinhard" ? "Reinhard" : "Macenko"} action={m === "original" ? <Badge>Input</Badge> : p.fallback ? <Badge tone="warning">Unchanged</Badge> : <Badge tone="teal">{fmtSeconds(p.seconds)}</Badge>}>
                    <img src={p.image} alt={`${m} patch`} style={{ width: "100%", borderRadius: 8, border: "1px solid var(--border)", aspectRatio: "1" }} />
                    <div className="row mt-2 num" style={{ fontSize: 12, gap: 10 }}>
                      <span>L* {fmtNum(p.stats.L.mean, 1)}</span>
                      <span>a* {fmtNum(p.stats.a.mean, 1)}</span>
                      <span>b* {fmtNum(p.stats.b.mean, 1)}</span>
                    </div>
                    {p.fallback && <p className="faint mt-2" style={{ fontSize: 12 }}>Too little stain to fit reliably; returned unchanged.</p>}
                  </Card>
                );
              })}
            </div>
            <div className="grid cols-2" style={{ alignItems: "start" }}>
              <Card title="Before / after" action={<Segmented label="Method" value={method} onChange={setMethod} options={[{ id: "macenko", label: "Macenko" }, { id: "reinhard", label: "Reinhard" }]} />}>
                <CompareSlider before={data.panels.original.image} after={data.panels[method].image} beforeLabel="Original" afterLabel={method === "macenko" ? "Macenko" : "Reinhard"} alt="Stain normalization" />
              </Card>
              <Card title="Colour distribution" sub="Share of pixels per CIELAB value" action={<Segmented label="Channel" value={channel} onChange={setChannel} options={[{ id: "L", label: "L*" }, { id: "a", label: "a*" }, { id: "b", label: "b*" }]} />}>
                <LineChart
                  key={channel}
                  ariaLabel={`Distribution of ${channel} channel for original, Reinhard and Macenko`}
                  height={220}
                  xLabel={`${channel}* value`}
                  series={METHODS.map((m) => {
                    const s = data.panels[m].stats[channel];
                    const n = s.hist.length;
                    return { name: m, color: COLORS[m], points: s.hist.map((v: number, k: number) => [s.range[0] + ((k + 0.5) / n) * (s.range[1] - s.range[0]), v]) as [number, number][] };
                  }).concat([
                    {
                      name: "reference",
                      color: "#f59e0b",
                      points: data.reference.stats[channel].hist.map((v: number, k: number, arr: number[]) => [data.reference.stats[channel].range[0] + ((k + 0.5) / arr.length) * (data.reference.stats[channel].range[1] - data.reference.stats[channel].range[0]), v]),
                      dashed: true,
                    } as any,
                  ])}
                />
              </Card>
            </div>
            <div className="grid cols-3" style={{ alignItems: "start" }}>
              <Card title="LAB statistics">
                <DataTable<any>
                  caption="LAB statistics per method"
                  rows={[...METHODS.map((m) => ({ m, s: data.panels[m].stats })), { m: "reference", s: data.reference.stats }]}
                  columns={[
                    { key: "m", label: "Image", render: (r) => r.m },
                    { key: "L", label: "L* mean", align: "right", render: (r) => fmtNum(r.s.L.mean, 1) },
                    { key: "a", label: "a* mean ± sd", align: "right", render: (r) => `${fmtNum(r.s.a.mean, 1)} ± ${fmtNum(r.s.a.std, 1)}` },
                    { key: "b", label: "b* mean ± sd", align: "right", render: (r) => `${fmtNum(r.s.b.mean, 1)} ± ${fmtNum(r.s.b.std, 1)}` },
                  ]}
                />
                <p className="faint mt-2" style={{ fontSize: 12 }}>
                  Stained pixels in this patch: {fmtPct(data.stained_fraction)}. Fit time (once per reference): Reinhard {fmtSeconds(data.panels.reinhard.fit_seconds)}, Macenko {fmtSeconds(data.panels.macenko.fit_seconds)}.
                </p>
              </Card>
              <Card title="Reference image" sub={data.reference.file}>
                <img src={data.reference.image} alt="Stain reference" style={{ width: "100%", borderRadius: 8, border: "1px solid var(--border)" }} />
              </Card>
              <Card title="Cross-slide consistency" sub="Previously reported · docs/experiments.md (5 sample slides)">
                <DataTable<any>
                  caption="Cross-slide standard deviation of mean LAB colour"
                  rows={[
                    { m: "Original", a: 10.568, b: 4.773 },
                    { m: "Reinhard", a: 0.835, b: 0.449 },
                    { m: "Macenko", a: 8.974, b: 1.343 },
                  ]}
                  columns={[
                    { key: "m", label: "Method", render: (r) => r.m },
                    { key: "a", label: "sd(mean a*)", align: "right", render: (r) => r.a.toFixed(3) },
                    { key: "b", label: "sd(mean b*)", align: "right", render: (r) => r.b.toFixed(3) },
                  ]}
                />
                <p className="faint mt-2" style={{ fontSize: 12 }}>Lower = more consistent colour between slides. The source figure is not stored in results/.</p>
              </Card>
            </div>
            <Callout tone="info" title="Consistency is not accuracy">
              {data.note} The deployed model was trained on Macenko-normalised patches, so Macenko is the default for inference.
            </Callout>
          </>
        )}
      </div>
    </>
  );
}
