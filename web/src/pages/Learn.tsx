import { useState } from "react";
import { ANALYSIS_STAGES, PipelineFlow, TRAINING_STAGES } from "../components/pipeline";
import { Callout, Card, PageHead, Segmented } from "../components/ui";
import { GLOSSARY } from "../content/glossary";
import { useStore } from "../app/store";

const REPO = "https://github.com/amankumar5345/End-to-end-mini-WSI-analysis-pipeline/blob/main/";

const LIMITS = [
  "The model was trained on only 12 CAMELYON16 slides and tested on 4; its metrics have wide uncertainty and do not generalise to clinical practice.",
  "Quality-control thresholds are heuristics tuned on a few sample slides and transfer poorly across scanners (e.g. faint 40× JPEG 2000 slides).",
  "Ink and fold detectors are simple colour rules and were never validated against hand labels.",
  "Macenko normalization can fail on patches with little stain; such patches are now left unchanged.",
  "Heatmaps are at patch resolution (≈128 µm); there is no pixel-level segmentation.",
  "Cross-centre generalisation was not measured.",
  "Benchmark latencies depend on the machine and were measured on synthetic tiles.",
  "Optional items (attention MIL, U-Net, Grad-CAM, HistoQC comparison) were not implemented.",
];

const DOCS = [
  ["Architecture", "docs/architecture.md"],
  ["Pipeline details", "docs/pipeline.md"],
  ["Datasets", "docs/datasets.md"],
  ["Model training", "docs/model-training.md"],
  ["Experiments & results", "docs/experiments.md"],
  ["Model card", "docs/model-card.md"],
  ["API reference", "docs/api.md"],
  ["Deployment", "docs/deployment.md"],
  ["Troubleshooting", "docs/troubleshooting.md"],
  ["Limitations", "docs/limitations.md"],
];

export function LearnPage() {
  const { explain, setExplain } = useStore();
  const [flow, setFlow] = useState<"a" | "t">("a");
  return (
    <>
      <PageHead
        eyebrow="Resources"
        title="Pipeline documentation"
        lede={<p className="page-lede">How every step works, what every term means, and what this project does not claim.</p>}
        actions={<Segmented label="Explanation level" value={explain} onChange={setExplain} options={[{ id: "simple", label: "Simple" }, { id: "technical", label: "Technical" }]} />}
      />
      <div className="stack-lg">
        <Callout tone="warning" title="Responsible use">
          This project is a research and educational prototype. It is not a medical device, has not been clinically validated, and must not be used for diagnosis, triage, treatment decisions or patient care.
        </Callout>
        <Card title="Workflows" action={<Segmented label="Workflow" value={flow} onChange={setFlow} options={[{ id: "a", label: "Slide analysis" }, { id: "t", label: "Model development" }]} />}>
          {flow === "a" ? <PipelineFlow key="a" infos={ANALYSIS_STAGES} initial="tissue" /> : <PipelineFlow key="t" infos={TRAINING_STAGES} initial="split" />}
        </Card>
        <Card title="Glossary" sub={explain === "simple" ? "Plain-language definitions" : "Technical definitions"}>
          <dl className="grid cols-2" style={{ gap: 14, margin: 0 }}>
            {Object.entries(GLOSSARY).map(([k, v], i) => (
              <div key={k} className="enter" style={{ ["--i" as any]: i }}>
                <dt style={{ fontWeight: 600 }}>{k}</dt>
                <dd className="muted" style={{ margin: "2px 0 0", fontSize: 13 }}>{explain === "simple" ? v.simple : v.technical}</dd>
              </div>
            ))}
          </dl>
        </Card>
        <div className="grid cols-2" style={{ alignItems: "start" }}>
          <Card title="Known limitations">
            <ul className="prose" style={{ margin: 0, paddingLeft: 18, fontSize: 13 }}>
              {LIMITS.map((l) => (
                <li key={l}>{l}</li>
              ))}
            </ul>
          </Card>
          <Card title="Detailed documentation" sub="In the repository">
            <div className="stack" style={{ gap: 6 }}>
              {DOCS.map(([t, p]) => (
                <a key={p} href={REPO + p} target="_blank" rel="noreferrer noopener" className="row between" style={{ fontSize: 13 }}>
                  <span>{t}</span>
                  <span className="mono faint">{p}</span>
                </a>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </>
  );
}
