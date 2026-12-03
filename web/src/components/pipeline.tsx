import { useState, type CSSProperties } from "react";
import { useStore } from "../app/store";
import type { Stage, StageStatus } from "../lib/api";
import { fmtSeconds } from "../lib/format";
import { Icon, type IconName } from "./icons";
import { KV, Progress, StatusBadge } from "./ui";

export interface StageInfo {
  key: string;
  title: string;
  icon: IconName;
  simple: string;
  technical: string;
  input: string;
  output: string;
  href?: string;
}

export const ANALYSIS_STAGES: StageInfo[] = [
  { key: "input", title: "Slide input", icon: "file", simple: "You pick a scanned microscope slide.", technical: "File is validated (extension, size, OpenSlide/PIL decode) and registered; uploads are stored under a sanitised name.", input: "SVS / TIFF / NDPI / PNG file", output: "Registered slide handle" },
  { key: "read", title: "Slide reading", icon: "microscope", simple: "The computer reads the image's size and how detailed it is.", technical: "OpenSlide metadata: level dimensions and downsamples, mpp-x/y, objective power, vendor. A worker-private reader is opened for the run.", input: "Slide file", output: "Pyramid levels, µm/pixel" },
  { key: "tissue", title: "Tissue detection", icon: "tissue", simple: "Finds where the tissue is so empty glass is ignored.", technical: "HSV saturation → Otsu threshold → morphological close/open → fill holes → remove objects < 200 px, on a ≤1024 px thumbnail.", input: "Low-resolution overview", output: "Binary tissue mask", href: "tissue" },
  { key: "tiling", title: "Patch extraction", icon: "grid", simple: "Cuts the tissue into small squares the AI can read.", technical: "Grid of 256 px patches at 0.5 µm/px keeping those with ≥50% mask coverage; a seeded uniform sample when capped. Coordinates only — pixels are read lazily.", input: "Tissue mask + pyramid", output: "Patch coordinates", href: "patches" },
  { key: "qc", title: "Quality control", icon: "shield", simple: "Throws away blurry, marked or faint squares.", technical: "Variance of Laplacian, Tenengrad, FFT high-frequency ratio, grey std, HSV ink and fold fractions vs fixed heuristic thresholds.", input: "Patch pixels", output: "Pass / reject + reasons", href: "qc" },
  { key: "stain", title: "Stain normalization", icon: "palette", simple: "Evens out colour differences between labs.", technical: "Macenko (default) or Reinhard against assets/stain_reference.png; patches with <1% stained pixels are left unchanged.", input: "QC-passed patches", output: "Colour-normalised patches", href: "stain" },
  { key: "inference", title: "AI inference", icon: "cpu", simple: "The trained model scores each square.", technical: "ResNet18 ONNX on CPU, 224 px INTER_AREA, ImageNet mean/std, softmax, 4-view flip TTA, batches of 16.", input: "Normalised patches", output: "P(tumour) per patch", href: "inference" },
  { key: "heatmap", title: "Probability heatmap", icon: "heat", simple: "Paints the scores back onto the slide as colours.", technical: "Patch-resolution raster of probabilities (viridis); unscored/QC-rejected areas are drawn differently from low scores.", input: "Patch scores + coordinates", output: "Heatmap overlay", href: "heatmap" },
  { key: "results", title: "Research results", icon: "results", simple: "Summarises what was measured and saves it.", technical: "Summary JSON + per-patch CSV under outputs/patholens/<run>/; exportable from Analysis Results.", input: "All stage outputs", output: "summary.json, patches.csv", href: "results" },
];

export const TRAINING_STAGES: StageInfo[] = [
  { key: "data", title: "Public dataset", icon: "database", simple: "12 CAMELYON16 lymph-node slides were downloaded.", technical: "6 normal + 6 tumour slides (9.96 GB) from the public CC0 AWS mirror.", input: "CAMELYON16", output: "12 WSIs + XML" },
  { key: "ann", title: "Annotation processing", icon: "layers", simple: "Expert-drawn tumour outlines are read from files.", technical: "ASAP XML polygons; Tumor/_0/_1 groups are tumour, _2/Exclude are not; shapely buffer(0) repairs geometry.", input: "XML annotations", output: "Tumour polygons" },
  { key: "label", title: "Patch labelling", icon: "grid", simple: "Each square is marked tumour or normal.", technical: "Tumour if ≥50% inside a polygon, normal if 0%, ambiguous patches dropped. 8,309 labelled patches.", input: "Patches + polygons", output: "Labelled manifest" },
  { key: "split", title: "Slide-level split", icon: "scale", simple: "Whole slides go to training, validation or test — never mixed.", technical: "6 train / 2 val / 4 test slides; leakage is asserted in code and tests.", input: "Manifest", output: "splits.csv" },
  { key: "train", title: "Model training", icon: "flask", simple: "The model learns from the training slides.", technical: "ResNet18 (ImageNet init), AdamW, cosine LR, class-weighted CE, AMP, Macenko, up to 15 epochs, early stopping (patience 4).", input: "6 training slides", output: "best.pt" },
  { key: "val", title: "Validation", icon: "target", simple: "Two separate slides pick the best version and the cut-off.", technical: "Best epoch by validation AUC (epoch 4); F1-optimal threshold 0.505 chosen on validation with TTA.", input: "2 validation slides", output: "Checkpoint + threshold" },
  { key: "test", title: "Held-out testing", icon: "check", simple: "Four never-seen slides measure performance once.", technical: "Tile AUC 0.8893, F1 0.5943 on 2,498 patches from 4 slides; slide-bootstrap CI.", input: "4 test slides", output: "Reported metrics" },
  { key: "onnx", title: "ONNX export", icon: "copy", simple: "The model is saved in a portable format.", technical: "torch.onnx opset 17, dynamic batch, PyTorch/ONNX parity < 1e-4.", input: "best.pt", output: "model_fp32.onnx" },
  { key: "int8", title: "INT8 quantization", icon: "gauge", simple: "A smaller, faster copy is made.", technical: "ONNX Runtime static QDQ quantization, per-channel, calibrated on slide patches.", input: "FP32 model", output: "model_int8.onnx" },
  { key: "edge", title: "Python & C++ inference", icon: "cpu", simple: "Both copies are run from Python and C++ and compared.", technical: "Same preprocessing contract; max abs logit difference 4.8e-7 (FP32) on the edge benchmark model.", input: "ONNX models", output: "Latency + parity" },
];

function NodeIcon({ icon, status }: { icon: IconName; status: StageStatus }) {
  return (
    <span className="node-icon">
      <span className="node-ring" />
      {status === "completed" ? (
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path className="check-draw" d="M20 6L9 17l-5-5" />
        </svg>
      ) : status === "failed" ? (
        <Icon name="x" size={19} />
      ) : (
        <Icon name={icon} size={19} />
      )}
    </span>
  );
}

export function PipelineFlow({ infos, stages, initial, compact }: { infos: StageInfo[]; stages?: Stage[] | null; initial?: string; compact?: boolean }) {
  const { explain } = useStore();
  const [sel, setSel] = useState<string | null>(initial ?? null);
  const byKey = new Map((stages ?? []).map((s) => [s.key, s]));
  const statusOf = (k: string): StageStatus => (byKey.get(k)?.status as StageStatus) ?? "pending";
  const info = infos.find((i) => i.key === sel) ?? null;
  const st = sel ? byKey.get(sel) : undefined;
  return (
    <div>
      <div className="flow" role="list" aria-label="Pipeline stages">
        {infos.map((s, i) => {
          const status = stages ? statusOf(s.key) : "pending";
          const next = infos[i + 1];
          const nextStatus = next && stages ? statusOf(next.key) : "pending";
          const stg = byKey.get(s.key);
          return (
            <div role="listitem" key={s.key} style={{ position: "relative" }} className="enter" >
              <button
                type="button"
                className={`node node-${status}`}
                aria-pressed={sel === s.key}
                aria-label={`${s.title}: ${status}`}
                onClick={() => setSel(sel === s.key ? null : s.key)}
                style={{ "--i": i } as CSSProperties}
              >
                <NodeIcon icon={s.icon} status={status} />
                <span className="node-title">{s.title}</span>
                {!compact && (
                  <span className="node-meta">
                    {stg?.status === "running" && stg.progress
                      ? `${stg.progress.done}/${stg.progress.total}`
                      : stg?.seconds !== null && stg?.seconds !== undefined && stg.status === "completed"
                        ? fmtSeconds(stg.seconds)
                        : stg?.status === "skipped"
                          ? "skipped"
                          : ""}
                  </span>
                )}
              </button>
              {next && (
                <span
                  className="node-link"
                  data-done={status === "completed" && ["completed", "running", "skipped", "failed"].includes(nextStatus)}
                  data-active={status === "completed" && nextStatus === "running"}
                  aria-hidden="true"
                >
                  <span />
                </span>
              )}
            </div>
          );
        })}
      </div>
      {info && (
        <div className="stage-detail" aria-live="polite">
          <div className="row between">
            <h3 style={{ fontSize: "var(--text-lg)" }}>{info.title}</h3>
            {stages && <StatusBadge status={statusOf(info.key)} />}
          </div>
          <p className="muted mt-2" style={{ maxWidth: "80ch" }}>{explain === "simple" ? info.simple : info.technical}</p>
          <div className="grid cols-2 mt-4">
            <KV
              items={[
                ["Input", info.input],
                ["Output", info.output],
                ...(st?.seconds !== null && st?.seconds !== undefined ? ([["Duration", fmtSeconds(st.seconds)]] as [string, string][]) : []),
              ]}
            />
            <div className="stack" style={{ gap: 8 }}>
              {st?.message && <div className="muted" style={{ fontSize: 13 }}>{st.message}</div>}
              {st?.status === "running" && st.progress && <Progress value={st.progress.done / Math.max(1, st.progress.total)} label={`${info.title} progress`} />}
              <details className="disclosure">
                <summary>
                  <Icon name="chevronRight" size={14} /> {explain === "simple" ? "Technical details" : "Simple explanation"}
                </summary>
                <div>{explain === "simple" ? info.technical : info.simple}</div>
              </details>
              {info.href && (
                <a href={`#/${info.href}`} style={{ fontSize: 13 }}>
                  Open {info.title.toLowerCase()} →
                </a>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
