import { useState } from "react";
import { ConfusionMatrix, LineChart } from "../components/charts";
import { Badge, Callout, Card, DataTable, ErrorState, Explain, Metric, PageHead, Skeleton, Tabs, Term } from "../components/ui";
import { fmtInt, fmtNum } from "../lib/format";
import { useResults } from "../lib/hooks";

function rocPoints(rows: { fpr: number; tpr: number }[]): [number, number][] {
  const pts = rows.map((r) => [r.fpr, r.tpr] as [number, number]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const step = Math.max(1, Math.floor(pts.length / 400));
  return pts.filter((_, i) => i % step === 0 || i === pts.length - 1);
}

function MetricsBlock({ m, label }: { m: any; label: string }) {
  return (
    <div className="grid cols-4">
      <Metric index={0} label="ROC-AUC" value={m.auc} format={(n) => n.toFixed(4)} term="ROC-AUC" tone="accent" foot={label} />
      <Metric index={1} label="F1 score" value={m.f1} format={(n) => n.toFixed(4)} term="F1 score" foot={`threshold ${fmtNum(m.threshold, 3)}`} />
      <Metric index={2} label="Precision" value={m.precision} format={(n) => n.toFixed(4)} term="Precision" />
      <Metric index={3} label="Recall" value={m.recall} format={(n) => n.toFixed(4)} term="Recall" />
      <Metric index={4} label="Accuracy" value={m.accuracy} format={(n) => n.toFixed(4)} term="Accuracy" foot="inflated by class imbalance" />
      <Metric index={5} label="Patches" value={m.n} foot={`${fmtInt(m.confusion.tp + m.confusion.fn)} labelled tumour`} />
    </div>
  );
}

export function PerformancePage() {
  const { data, error, loading, retry } = useResults();
  const [tab, setTab] = useState<"test" | "val" | "slide" | "history" | "smoke">("test");
  const cam = data?.camelyon16;
  const M = cam?.metrics;
  const head = (
    <PageHead
      eyebrow="Artificial intelligence"
      title="Model performance"
      lede={
        <Explain
          simple="How well the model did on slides it never saw during training. Every number on this page is read from a saved experiment file in results/; nothing is re-computed or estimated in the browser."
          technical="ResNet18 trained on 6 CAMELYON16 slides, model selection on 2 validation slides (best epoch by AUC, F1 threshold 0.505 with 4-view TTA), single evaluation on 4 held-out slides. Tile metrics plus slide-resampling bootstrap CIs."
        />
      }
    />
  );
  if (loading)
    return (
      <>
        {head}
        <Skeleton h={300} />
      </>
    );
  if (error || !M)
    return (
      <>
        {head}
        {error ? <ErrorState error={error} onRetry={retry} /> : <Callout tone="warning">results/camelyon16_metrics.json was not found.</Callout>}
      </>
    );
  const splits: any[] = cam.splits ?? [];
  const bs = M.test_bootstrap_by_slide ?? {};
  const hist: any[] = cam.history ?? [];
  const best = hist.length ? hist.reduce((a, b) => (b.val_auc > a.val_auc ? b : a)).epoch : null;
  const smoke = data.synthetic_smoke;
  return (
    <>
      {head}
      <div className="stack-lg">
        <div className="row">
          <Badge tone="accent">Previously reported</Badge>
          <Badge>Real data · CAMELYON16 12-slide subset</Badge>
          <span className="faint" style={{ fontSize: 12 }}>
            Source: <span className="mono">results/camelyon16_*.{"{json,csv}"}</span>
          </span>
        </div>
        <Card title="Dataset split" sub="Whole slides are assigned to exactly one set, so no patch leaks between them">
          <div className="grid cols-3">
            {(["train", "val", "test"] as const).map((s) => {
              const rows = splits.filter((r) => r.split === s);
              return (
                <div key={s}>
                  <div className="row between">
                    <strong>{s === "train" ? "Training" : s === "val" ? "Validation" : "Held-out test"}</strong>
                    <span className="num muted">{rows.length} slides</span>
                  </div>
                  <div className="faint mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                    {rows.map((r) => r.slide_id).join(", ")}
                  </div>
                  <div className="faint" style={{ fontSize: 12, marginTop: 4 }}>
                    {rows.filter((r) => r.slide_label === 1).length} tumour · {rows.filter((r) => r.slide_label === 0).length} normal
                  </div>
                </div>
              );
            })}
          </div>
        </Card>
        <Tabs
          label="Evaluation views"
          value={tab}
          onChange={setTab}
          tabs={[
            { id: "test", label: "Held-out test (tile)" },
            { id: "val", label: "Validation" },
            { id: "slide", label: "Slide level" },
            { id: "history", label: "Training history" },
            { id: "smoke", label: "Synthetic smoke test" },
          ]}
        />
        <div className="tab-panel stack-lg" key={tab}>
          {tab === "test" && (
            <>
              <MetricsBlock m={M.test} label={`${M.test_slides} held-out slides`} />
              <div className="grid cols-2" style={{ alignItems: "start" }}>
                <Card title="ROC curve" sub={`${fmtInt(M.test.n)} held-out patches · AUC ${fmtNum(M.test.auc, 4)}`}>
                  {cam.roc ? (
                    <LineChart ariaLabel="ROC curve on held-out patches" series={[{ name: "ResNet18 + TTA", color: "var(--accent)", points: rocPoints(cam.roc) }]} xDomain={[0, 1]} yDomain={[0, 1]} diagonal xLabel="False positive rate" yLabel="True positive rate" height={280} />
                  ) : (
                    <p className="faint">ROC data not saved.</p>
                  )}
                </Card>
                <Card title="Confusion matrix" sub={`At the validation-selected threshold ${fmtNum(M.test.threshold, 3)}`}>
                  <ConfusionMatrix {...M.test.confusion} />
                  <p className="faint mt-4" style={{ fontSize: 12 }}>
                    Precision–recall curve: not shown — per-patch test predictions are not stored in <span className="mono">results/</span>, and it is not reconstructed from the ROC.
                  </p>
                </Card>
              </div>
              <Card title="Uncertainty" sub="95% intervals from resampling the 4 held-out slides (1,000 bootstrap replicates)">
                <DataTable<any>
                  caption="Slide-bootstrap confidence intervals"
                  rows={["auc", "f1", "precision", "recall", "accuracy"].filter((k) => bs[k]).map((k) => ({ k, ...bs[k] }))}
                  columns={[
                    { key: "k", label: "Metric", render: (r) => <Term term={r.k === "auc" ? "ROC-AUC" : r.k === "f1" ? "F1 score" : r.k[0].toUpperCase() + r.k.slice(1)}>{r.k.toUpperCase()}</Term> },
                    { key: "p", label: "Point", align: "right", render: (r) => fmtNum(r.point, 4) },
                    { key: "lo", label: "2.5%", align: "right", render: (r) => fmtNum(r.ci_low, 4) },
                    { key: "hi", label: "97.5%", align: "right", render: (r) => fmtNum(r.ci_high, 4) },
                  ]}
                />
                <div className="mt-4">
                  <Callout tone="warning" title="Read with care">
                    Four test slides give very wide intervals (F1 anywhere from 0 to 0.75). Only about 6% of held-out patches are tumour, which is why accuracy (0.937) looks high while F1 is 0.594. These results come from a deliberately small subset and say nothing about clinical performance or the full CAMELYON16 benchmark.
                  </Callout>
                </div>
              </Card>
              {M["test_baseline_at_0.5"] ? (
                <p className="faint" style={{ fontSize: 12 }}>
                  For reference, the same predictions at the default 0.5 threshold give F1 {fmtNum(M["test_baseline_at_0.5"].f1, 4)}. The threshold was chosen on validation slides only; the test set was never used for selection.
                </p>
              ) : null}
            </>
          )}
          {tab === "val" && (
            <>
              <Callout tone="info">Validation slides were used to choose the best epoch and the decision threshold, so these numbers are optimistic by construction. Use the held-out test tab for the unbiased estimate.</Callout>
              <MetricsBlock m={M.val} label="2 validation slides · TTA" />
              <Card title="Confusion matrix (validation)">
                <ConfusionMatrix {...M.val.confusion} />
              </Card>
            </>
          )}
          {tab === "slide" && (
            <>
              <p className="muted">One score per slide from its patch probabilities, then compared with the slide label. With only 4 test slides each slide moves the metric by 25 points.</p>
              <div className="grid cols-2">
                {[
                  ["Max patch probability", M.test_slide_max],
                  ["Mean patch probability", M.test_slide_mean],
                ].map(([label, m]: any) => (
                  <Card key={label} title={label} sub={`${m.slides} slides · threshold ${fmtNum(m.threshold, 3)}`}>
                    <div className="grid cols-2" style={{ gap: 10 }}>
                      <div><div className="faint">AUC</div><div className="num" style={{ fontSize: "1.3rem" }}>{fmtNum(m.auc, 3)}</div></div>
                      <div><div className="faint">F1</div><div className="num" style={{ fontSize: "1.3rem" }}>{fmtNum(m.f1, 3)}</div></div>
                    </div>
                    <div className="mt-4"><ConfusionMatrix {...m.confusion} /></div>
                  </Card>
                ))}
              </div>
            </>
          )}
          {tab === "history" && (
            <>
              {hist.length ? (
                <div className="grid cols-2">
                  <Card title="Loss per epoch" sub="Class-weighted cross-entropy">
                    <LineChart
                      ariaLabel="Training and validation loss"
                      series={[
                        { name: "training loss", color: "var(--accent)", points: hist.map((r) => [r.epoch, r.train_loss]) },
                        { name: "validation loss", color: "var(--accent-2)", points: hist.map((r) => [r.epoch, r.val_loss]) },
                      ]}
                      markers={best ? [{ x: best, label: "best epoch" }] : undefined}
                      xLabel="epoch"
                    />
                  </Card>
                  <Card title="Validation AUC per epoch" sub="Single view (no TTA) during training">
                    <LineChart ariaLabel="Validation AUC per epoch" series={[{ name: "validation AUC", color: "var(--success)", points: hist.map((r) => [r.epoch, r.val_auc]) }]} markers={best ? [{ x: best, label: "best" }] : undefined} xLabel="epoch" />
                  </Card>
                </div>
              ) : (
                <p className="faint">No training history saved.</p>
              )}
              <Card title="Training configuration" sub="From the config embedded in results/camelyon16_metrics.json">
                <DataTable<any>
                  caption="Training configuration"
                  rows={Object.entries(cam.training ?? {}).map(([k, v]) => ({ k, v }))}
                  columns={[
                    { key: "k", label: "Setting", render: (r) => r.k.replace(/_/g, " ") },
                    { key: "v", label: "Value", render: (r) => <span className="mono">{String(r.v)}</span> },
                  ]}
                />
                <p className="faint mt-2" style={{ fontSize: 12 }}>Early stopping ended the run after {hist.length} of {cam.training?.epochs} epochs; epoch {best} had the best validation AUC and was kept.</p>
              </Card>
            </>
          )}
          {tab === "smoke" && (
            <>
              <Callout tone="warning" title="Synthetic data — not a performance result">
                The smoke test trains on 360 artificially generated tiles for 2 epochs to prove the training, evaluation and export code runs. A perfect score here only means the synthetic task is trivial.
              </Callout>
              {smoke?.metrics ? (
                <div className="grid cols-4">
                  <Metric label="AUC (synthetic)" value={smoke.metrics.test.auc} format={(n) => n.toFixed(3)} />
                  <Metric label="F1 (synthetic)" value={smoke.metrics.test.f1} format={(n) => n.toFixed(3)} />
                  <Metric label="Test tiles" value={smoke.metrics.test_tiles} />
                  <Metric label="Epochs" value={smoke.metrics.epochs_run} />
                </div>
              ) : (
                <p className="faint">Not available.</p>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}
