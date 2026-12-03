import { useStore } from "../app/store";
import { Icon } from "../components/icons";
import { ANALYSIS_STAGES, PipelineFlow } from "../components/pipeline";
import { Badge, Callout, Card, DataTable, ErrorState, Explain, Metric, NeedsAnalysis, PageHead, StatusBadge } from "../components/ui";
import { urls, type Stage } from "../lib/api";
import { fmtInt, fmtNum, fmtPct, fmtSeconds } from "../lib/format";

export function ResultsPage() {
  const { analysis, slide } = useStore();
  if (!analysis || !slide || analysis.slide.id !== slide.id)
    return (
      <>
        <PageHead eyebrow="Workspace" title="Analysis results" />
        <NeedsAnalysis what="The results summary" />
      </>
    );
  const s = analysis.summary ?? {};
  const done = analysis.status === "completed";
  return (
    <>
      <PageHead
        eyebrow="Workspace"
        title="Analysis results"
        lede={
          <Explain
            simple="A summary of what was measured on this slide in this session, with every stage's status and duration. Numbers here come from this run, not from earlier experiments."
            technical="Snapshot of the server-side run (stage timings from perf counters, metrics from wsipipe). Exports: per-patch CSV (coordinates, QC metrics, reasons, probabilities) and a JSON summary."
          />
        }
        actions={
          done ? (
            <>
              <a className="btn" href={urls.exportCsv(analysis.id)} download>
                <Icon name="download" size={16} /> Patches CSV
              </a>
              <a className="btn" href={urls.exportJson(analysis.id)} download>
                <Icon name="download" size={16} /> Summary JSON
              </a>
              {s.patches_scored > 0 && (
                <a className="btn" href={urls.image(analysis.id, "heatmap")} download={`heatmap_${analysis.id}.png`}>
                  <Icon name="image" size={16} /> Heatmap PNG
                </a>
              )}
            </>
          ) : undefined
        }
      />
      <div className="stack-lg">
        <div className="row">
          <StatusBadge status={analysis.status} />
          <Badge tone="teal">Measured in this session</Badge>
          <span className="faint mono" style={{ fontSize: 12 }}>
            run {analysis.id} · {analysis.slide.name}
          </span>
        </div>
        {analysis.error && <ErrorState error={{ body: analysis.error }} />}
        {analysis.notices.map((n) => (
          <Callout key={n} tone="warning">
            {n}
          </Callout>
        ))}
        <div className="grid cols-4">
          <Metric index={0} label="Tissue coverage" value={s.tissue_fraction ?? null} format={(n) => fmtPct(n)} term="Tissue mask" />
          <Metric index={1} label="Patches analysed" value={s.patches_extracted ?? null} foot={s.sampled ? `sampled from ${fmtInt(s.patches_available)}` : "all available"} term="Patch" />
          <Metric index={2} label="QC pass rate" value={s.qc_pass_rate ?? null} format={(n) => fmtPct(n)} foot={`${fmtInt(s.patches_qc_passed)} passed`} term="Quality control" />
          <Metric
            index={3}
            label="Patches scored"
            value={s.patches_scored ?? null}
            foot={s.patches_scored ? `${fmtInt(s.above_threshold)} at or above ${fmtNum(s.threshold, 3)}` : "inference skipped"}
            term="Inference"
          />
        </div>
        {s.patches_scored > 0 && (
          <Callout tone="info" title="How to read the scores">
            Mean model-predicted tumour probability {fmtNum(s.mean_probability, 3)}, highest {fmtNum(s.max_probability, 3)}. {analysis.model?.is_real
              ? "These are research inference outputs from a model trained on 12 CAMELYON16 lymph-node slides; on other tissue types or scanners they are not meaningful, and they are never a diagnosis."
              : `The model used here (provenance "${analysis.model?.provenance ?? "unknown"}") is not the CAMELYON16 model, so these scores have no pathological meaning.`}
          </Callout>
        )}
        <Card title="Pipeline stages">
          <PipelineFlow infos={ANALYSIS_STAGES} stages={analysis.stages} />
          <div className="mt-4">
            <DataTable<Stage>
              caption="Stage status and timing"
              rows={analysis.stages}
              columns={[
                { key: "title", label: "Stage", render: (r) => r.title },
                { key: "status", label: "Status", render: (r) => <StatusBadge status={r.status} /> },
                { key: "seconds", label: "Duration", align: "right", render: (r) => (r.status === "completed" ? fmtSeconds(r.seconds) : "—"), sort: (r) => r.seconds ?? -1 },
                { key: "message", label: "Result", render: (r) => <span className="muted" style={{ whiteSpace: "normal" }}>{r.message || "—"}</span> },
              ]}
            />
          </div>
        </Card>
        {analysis.model && (
          <Card title="Model used">
            <div className="grid cols-4" style={{ fontSize: 13 }}>
              <div>
                <div className="faint">Model</div>
                {analysis.model.arch} · ONNX {analysis.model.precision}
              </div>
              <div>
                <div className="faint">Provenance</div>
                {analysis.model.provenance}
              </div>
              <div>
                <div className="faint">Decision threshold</div>
                <span className="num">{fmtNum(analysis.model.threshold, 3)}</span> <span className="faint">— {analysis.model.threshold_source}</span>
              </div>
              <div>
                <div className="faint">SHA-256</div>
                <span className="mono" style={{ fontSize: 11 }}>{analysis.model.sha256?.slice(0, 16)}…</span>
              </div>
            </div>
          </Card>
        )}
      </div>
    </>
  );
}
