import { useState } from "react";
import { go } from "../app/routes";
import { stageOf, useStore } from "../app/store";
import { Icon, type IconName } from "../components/icons";
import { ANALYSIS_STAGES, PipelineFlow, TRAINING_STAGES } from "../components/pipeline";
import { Badge, Button, Card, Empty, Metric, Segmented, Skeleton, Tooltip } from "../components/ui";
import { api, type ApiError } from "../lib/api";
import { fmtDims, fmtInt, fmtNum, fmtPct, fmtSeconds } from "../lib/format";
import { useAsync, useResults } from "../lib/hooks";

const CAPABILITIES: { icon: IconName; title: string; text: string }[] = [
  { icon: "microscope", title: "Gigapixel viewing", text: "Streams only the visible part of the slide from its image pyramid, so huge scans open instantly." },
  { icon: "tissue", title: "Tissue detection", text: "Separates tissue from empty glass with colour thresholding and shape clean-up." },
  { icon: "shield", title: "Quality checks", text: "Flags blurry, faint, inked or folded patches before they reach the model." },
  { icon: "palette", title: "Colour normalization", text: "Reinhard and Macenko methods reduce staining differences between labs." },
  { icon: "cpu", title: "CPU inference", text: "A ResNet18 exported to ONNX runs on an ordinary CPU in FP32 or INT8." },
  { icon: "chart", title: "Honest evaluation", text: "Real held-out results, kept separate from synthetic smoke tests and benchmarks." },
];

export function OverviewPage() {
  const { slide, setSlide, analysis, models, defaultModel, toast } = useStore();
  const results = useResults();
  const recent = useAsync(() => api.recent(), [analysis?.status]);
  const [flow, setFlow] = useState<"analysis" | "training">("analysis");
  const [opening, setOpening] = useState(false);

  const openSample = async () => {
    setOpening(true);
    try {
      const meta = await api.openSample("CMU-1-Small-Region.svs");
      setSlide(meta);
      go("explorer");
    } catch (e) {
      const err = e as ApiError;
      toast({ kind: "error", title: err.body.title, body: [err.body.detail, err.body.hint].filter(Boolean).join(" ") });
    } finally {
      setOpening(false);
    }
  };

  const cam = results.data?.camelyon16;
  const test = cam?.metrics?.test;
  const splits: any[] = cam?.splits ?? [];
  const tiling = analysis?.tiling;
  const qc = stageOf(analysis, "qc");
  const inf = stageOf(analysis, "inference");
  const model = models?.find((m) => m.key === defaultModel);

  return (
    <div className="stack-lg">
      <section className="hero enter">
        <div className="eyebrow">PathoLens AI · Whole Slide Image Intelligence &amp; Research Workspace</div>
        <h1>From gigapixel pathology images to intelligent research insights.</h1>
        <p>
          This platform breaks large digital microscope images into smaller regions, checks their quality, standardizes their appearance and applies an AI model to produce research predictions and visual maps.
        </p>
        <div className="row mt-6" style={{ gap: 10 }}>
          <a className="btn btn-primary btn-lg" href="#/new">
            <Icon name="plus" size={18} /> Start new analysis
          </a>
          <Button size="lg" icon="microscope" onClick={openSample} disabled={opening}>
            {opening ? "Opening…" : "Explore sample slide"}
          </Button>
        </div>
        <p className="faint" style={{ fontSize: 12.5, marginTop: 16 }}>
          Engine: <span className="mono">wsipipe</span>. Research and educational prototype — not a medical device.
        </p>
      </section>

      <div>
        <div className="row between" style={{ marginBottom: 10 }}>
          <h2 style={{ fontSize: "var(--text-xl)" }}>This session</h2>
          {analysis ? <Badge tone="teal">Measured now · {analysis.slide.name}</Badge> : <Badge>No analysis yet</Badge>}
        </div>
        {analysis && slide ? (
          <div className="grid cols-4">
            <Metric index={0} label="Image dimensions" text={<span style={{ fontSize: "1.15rem" }}>{fmtDims(slide.width, slide.height)}</span>} foot={`${slide.megapixels} megapixels`} term="WSI" />
            <Metric index={1} label="Tissue coverage" value={analysis.tissue.fraction ?? null} format={(n) => fmtPct(n)} foot={`${analysis.tissue.regions ?? "—"} region(s)`} term="Tissue mask" />
            <Metric index={2} label="Patches extracted" value={tiling?.sampled ?? null} foot={tiling?.capped ? `sample of ${fmtInt(tiling.available)} available` : "all tissue patches"} term="Patch" />
            <Metric index={3} label="QC passed" value={qc?.metrics.passed ?? null} foot={qc?.metrics.pass_rate !== undefined ? `${fmtPct(qc.metrics.pass_rate)} pass rate` : qc?.status} term="Quality control" tone="success" />
            <Metric index={4} label="Patches scored by AI" value={inf?.status === "completed" ? inf.metrics.scored : null} text={inf?.status === "skipped" ? <span style={{ fontSize: "1rem" }} className="muted">Skipped</span> : undefined} foot={inf?.status === "skipped" ? inf.message.slice(0, 70) : "QC-passed patches"} term="Inference" />
            <Metric index={5} label="Inference duration" text={inf?.status === "completed" ? fmtSeconds(inf.seconds) : "—"} foot={inf?.metrics.throughput ? `${fmtNum(inf.metrics.throughput, 1)} patches/s` : undefined} />
            <Metric index={6} label="Model runtime" text={<span style={{ fontSize: "1.05rem" }}>{analysis.model ? `ONNX ${analysis.model.precision}` : "—"}</span>} foot={analysis.model ? `${analysis.model.arch} · CPU · TTA ${analysis.model.tta ? "4 views" : "off"}` : "no model used"} term="ONNX" />
            <Metric index={7} label="Total pipeline time" text={fmtSeconds(analysis.summary?.total_seconds ?? null)} foot={analysis.status} />
          </div>
        ) : (
          <Card>
            <Empty
              icon="flask"
              title="No analysis in this session yet"
              action={
                <div className="row">
                  <a className="btn btn-primary" href="#/new">
                    <Icon name="plus" size={16} /> New analysis
                  </a>
                  <Button icon="microscope" onClick={openSample} disabled={opening}>
                    Use the 1.8 MB sample
                  </Button>
                </div>
              }
            >
              Session metrics (tissue coverage, patch counts, QC pass rate, inference time) appear here once a slide has been processed. Nothing is shown until it is actually measured.
            </Empty>
          </Card>
        )}
      </div>

      <Card
        title="How the pipeline works"
        sub="Click any step for a plain-language explanation and the technical details."
        action={
          <Segmented
            label="Workflow"
            value={flow}
            onChange={setFlow}
            options={[
              { id: "analysis", label: "Slide analysis" },
              { id: "training", label: "Model development" },
            ]}
          />
        }
      >
        {flow === "analysis" ? (
          <PipelineFlow key="a" infos={ANALYSIS_STAGES} stages={analysis?.stages} />
        ) : (
          <>
            <p className="faint" style={{ fontSize: 12.5, marginBottom: 8 }}>
              Done once, offline, on a GPU. Analysing a slide never retrains the model.
            </p>
            <PipelineFlow key="t" infos={TRAINING_STAGES} />
          </>
        )}
      </Card>

      <div className="grid cols-3">
        <Card index={0} title="Model evaluation" sub="Previously reported · CAMELYON16 12-slide subset" action={<Badge tone="accent">Real data</Badge>}>
          {results.loading ? (
            <Skeleton h={120} />
          ) : test ? (
            <div className="stack">
              <div className="grid cols-2" style={{ gap: 10 }}>
                {[
                  ["Tile ROC-AUC", fmtNum(test.auc, 4), "ROC-AUC"],
                  ["Tile F1", fmtNum(test.f1, 4), "F1 score"],
                  ["Precision", fmtNum(test.precision, 4), "Precision"],
                  ["Recall", fmtNum(test.recall, 4), "Recall"],
                ].map(([l, v, t]) => (
                  <div key={l}>
                    <div className="faint" style={{ fontSize: 12 }}>
                      <Tooltip content={t}>{l}</Tooltip>
                    </div>
                    <div className="num" style={{ fontSize: "1.25rem" }}>{v}</div>
                  </div>
                ))}
              </div>
              <p className="faint" style={{ fontSize: 12 }}>
                {fmtInt(test.n)} held-out patches from {cam.metrics.test_slides} slides. Small sample: not evidence of clinical performance.
              </p>
              <a href="#/performance" style={{ fontSize: 13 }}>
                Full evaluation →
              </a>
            </div>
          ) : (
            <p className="muted">results/camelyon16_metrics.json is not available.</p>
          )}
        </Card>

        <Card index={1} title="Available models" sub={`Read from weights/ on this server`}>
          {models === null ? (
            <Skeleton h={100} />
          ) : (
            <div className="stack">
              {models.map((m) => (
                <div key={m.key} className="row between">
                  <span>
                    <strong>ResNet18 · {m.label}</strong>
                    <div className="faint" style={{ fontSize: 12 }}>{m.available ? `${m.size_mb} MB · ${m.provenance}` : m.reason}</div>
                  </span>
                  {m.available ? <Badge tone={m.is_real ? "success" : "warning"}>{m.is_real ? "Real" : m.is_synthetic ? "Synthetic" : m.provenance}</Badge> : <Badge>Missing</Badge>}
                </div>
              ))}
              {!model && (
                <p className="faint" style={{ fontSize: 12 }}>
                  Without the CAMELYON16 model, every preprocessing step still runs; inference is skipped rather than faked.{" "}
                  <a href="#/inference">How to add it</a>
                </p>
              )}
            </div>
          )}
        </Card>

        <Card index={2} title="Data used" sub="Three separate sources" action={<a href="#/datasets" style={{ fontSize: 13 }}>Details →</a>}>
          <div className="stack" style={{ gap: 10, fontSize: 13 }}>
            <div className="row between">
              <span>CAMELYON16 subset</span>
              <span className="num muted">{splits.length || 12} slides · 8,309 patches</span>
            </div>
            <div className="row between">
              <span>OpenSlide test slides</span>
              <span className="num muted">6 slides · unlabelled</span>
            </div>
            <div className="row between">
              <span>Synthetic smoke set</span>
              <span className="num muted">360 generated tiles</span>
            </div>
            {splits.length > 0 && (
              <div className="split-bar" aria-label="Slide split: train, validation, test">
                {(["train", "val", "test"] as const).map((s, i) => {
                  const n = splits.filter((r) => r.split === s).length;
                  return (
                    <div key={s} style={{ flex: n, background: ["var(--accent)", "#0891b2", "#d97706"][i] }}>
                      {s} {n}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </Card>
      </div>

      <div className="grid cols-3">
        {CAPABILITIES.map((c, i) => (
          <Card key={c.title} hover index={i}>
            <div className="row" style={{ gap: 12, alignItems: "flex-start", flexWrap: "nowrap" }}>
              <span className="empty-icon" style={{ width: 38, height: 38, borderRadius: 10, color: "var(--accent-2)" }}>
                <Icon name={c.icon} size={18} />
              </span>
              <div>
                <strong>{c.title}</strong>
                <p className="muted" style={{ fontSize: 13, marginTop: 2 }}>{c.text}</p>
              </div>
            </div>
          </Card>
        ))}
      </div>

      {recent.data && recent.data.saved.length > 0 && (
        <Card title="Saved analyses" sub="Persisted to outputs/patholens/ on this server">
          <div className="stack" style={{ gap: 8 }}>
            {recent.data.saved.map((r: any) => (
              <div key={r.id} className="row between" style={{ fontSize: 13 }}>
                <span>
                  <span className="mono">{r.summary?.slide ?? r.id}</span> <span className="faint">· {new Date((r.created ?? 0) * 1000).toLocaleString()}</span>
                </span>
                <span className="num muted">
                  {fmtInt(r.summary?.patches_extracted)} patches · {fmtPct(r.summary?.qc_pass_rate)} QC pass · {r.summary?.patches_scored ? `${fmtInt(r.summary.patches_scored)} scored` : "not scored"}
                </span>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
