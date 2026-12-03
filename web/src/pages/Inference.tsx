import { stageOf, useStore } from "../app/store";
import { Badge, Button, Callout, Card, Empty, Explain, KV, Metric, PageHead, Progress, StatusBadge, Term } from "../components/ui";
import type { ModelInfo } from "../lib/api";
import { fmtInt, fmtNum, fmtSeconds } from "../lib/format";

function ModelCard({ m, index }: { m: ModelInfo; index: number }) {
  return (
    <Card
      index={index}
      title={`ResNet18 · ${m.label}`}
      sub={<span className="mono">{m.path}</span>}
      action={m.available ? <Badge tone={m.is_real ? "success" : "warning"} dot>{m.is_real ? "Real CAMELYON16" : m.is_synthetic ? "Synthetic — not for real tissue" : m.provenance}</Badge> : <Badge>Not installed</Badge>}
    >
      {m.available ? (
        <KV
          items={[
            ["Architecture", m.arch],
            ["Runtime", m.runtime],
            ["Precision", <Term key="p" term={m.label}>{m.label}</Term>],
            ["Input", `1 × 3 × ${m.input_size} × ${m.input_size} (RGB)`],
            ["Preprocessing", `INTER_AREA resize, /255, mean ${m.mean?.join(", ")}, std ${m.std?.join(", ")}`],
            ["Output", "2 logits → softmax → P(tumour)"],
            ["Test-time augmentation", `${m.tta_views} flip views`],
            ["Decision threshold", `${fmtNum(m.threshold, 3)} — ${m.threshold_source}`],
            ["File size", `${m.size_mb} MB`],
            ["SHA-256", <span key="s" title={m.sha256}>{m.sha256?.slice(0, 20)}… {m.sha256_verified ? "✓ matches metadata" : "(no reference hash in metadata)"}</span>],
          ]}
        />
      ) : (
        <p className="muted" style={{ fontSize: 13 }}>{m.reason}</p>
      )}
    </Card>
  );
}

export function InferencePage() {
  const { analysis, slide, models, defaultModel, system, refreshModels } = useStore();
  const st = stageOf(analysis, "inference");
  const real = models?.find((m) => m.key === defaultModel);
  return (
    <>
      <PageHead
        eyebrow="Artificial intelligence"
        title="Model inference"
        lede={
          <Explain
            simple="A trained image-recognition model looks at each quality-checked patch and outputs a score between 0 and 1: its estimated probability that the patch resembles tumour tissue from its training data."
            technical="ONNX Runtime CPUExecutionProvider, one cached session per model file; batches of 16 patches, each scored over 4 flip views and averaged (the protocol behind the reported metrics). Preprocessing is identical to the Python/C++ export contract."
          />
        }
        actions={<Button icon="reset" onClick={refreshModels}>Re-scan weights/</Button>}
      />
      <div className="stack-lg">
        {models && !real && (
          <Card>
            <Empty icon="cpu" title="The real CAMELYON16 model is not installed">
              Model weights are not stored in Git. Tissue detection, patch extraction, QC and stain normalization all work without it; inference is skipped and nothing is substituted. To enable it, export the trained checkpoint and place the files in <code>weights/</code>:
            </Empty>
            <pre className="mono" style={{ background: "var(--bg-2)", border: "1px solid var(--border)", borderRadius: 8, padding: 14, overflowX: "auto", fontSize: 12.5, margin: 0 }}>
{`# from the CAMELYON16 checkpoint (see docs/model-training.md to reproduce it)
python scripts/export_onnx.py --weights weights/camelyon16/best.pt --out weights/model_fp32.onnx
python scripts/quantize_onnx.py --onnx weights/model_fp32.onnx --out weights/model_int8.onnx \\
    --slide data/raw/camelyon16/training/tumor/tumor_075.tif --limit 300
# then press "Re-scan weights/" above`}
            </pre>
          </Card>
        )}
        <div className="grid cols-2">{models?.map((m, i) => <ModelCard key={m.key} m={m} index={i} />)}</div>

        <Card title="Inference in this session" action={st ? <StatusBadge status={st.status} /> : undefined}>
          {!analysis || !slide || analysis.slide.id !== slide.id || !st ? (
            <p className="muted">No analysis yet. Start one from <a href="#/new">New Analysis</a>; model, TTA, stain method and patch limit are chosen there.</p>
          ) : st.status === "running" ? (
            <div className="stack">
              <span className="num">{fmtInt(st.progress?.done)} / {fmtInt(st.progress?.total)} patches</span>
              <Progress value={(st.progress?.done ?? 0) / Math.max(1, st.progress?.total ?? 1)} label="Inference progress" />
            </div>
          ) : st.status === "completed" ? (
            <div className="grid cols-4">
              <Metric index={0} label="Patches scored" value={st.metrics.scored} />
              <Metric index={1} label="Inference duration" text={fmtSeconds(st.seconds)} foot={`model ${fmtSeconds(st.metrics.model_seconds)} · reading ${fmtSeconds(st.metrics.read_seconds)}`} />
              <Metric index={2} label="Throughput" value={st.metrics.throughput} format={(n) => `${n.toFixed(1)}/s`} foot="patches per second, end to end" />
              <Metric index={3} label="Model time per patch" value={st.metrics.ms_per_patch} format={(n) => `${n.toFixed(1)} ms`} foot={`${st.metrics.tta_views} view(s) each`} />
            </div>
          ) : (
            <Callout tone={st.status === "failed" ? "error" : "warning"}>{st.message || st.status}</Callout>
          )}
        </Card>

        <Card title="Runtime environment" sub="Reported by this server">
          <KV
            items={[
              ["ONNX Runtime", system?.onnxruntime.available ? `${system.onnxruntime.version} · ${system.onnxruntime.providers?.join(", ")}` : "not installed"],
              ["CPU cores", system?.cpu_count ?? "—"],
              ["Python", system?.python ?? "—"],
              ["GPU", "not used — CPU-only is the supported baseline"],
            ]}
          />
        </Card>
      </div>
    </>
  );
}
