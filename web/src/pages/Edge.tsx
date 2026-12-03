import { HBars } from "../components/charts";
import { Badge, Callout, Card, DataTable, ErrorState, Explain, KV, Metric, PageHead, Skeleton, Term } from "../components/ui";
import { fmtNum } from "../lib/format";
import { useResults } from "../lib/hooks";

const RUNS = [
  { key: "python_fp32", label: "Python · ORT FP32", color: "var(--accent)" },
  { key: "python_int8", label: "Python · ORT INT8", color: "#818cf8" },
  { key: "cpp_fp32", label: "C++ · ORT FP32", color: "var(--accent-2)" },
  { key: "cpp_int8", label: "C++ · ORT INT8", color: "#67e8f9" },
];

export function EdgePage() {
  const { data, error, loading, retry } = useResults();
  const head = (
    <PageHead
      eyebrow="Artificial intelligence"
      title="Edge benchmark"
      lede={
        <Explain
          simple="AI models can be converted into formats that are easier and faster to run. This project compares different formats and programming environments to study their performance."
          technical="The ResNet18 is exported to ONNX (FP32) and statically quantised to INT8 (QDQ, per-channel). Both are timed with ONNX Runtime from Python and from a C++ CMake app using batch size 1 on CPU; outputs are compared tile-by-tile."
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
  if (error) return <>{head}<ErrorState error={error} onRetry={retry} /></>;
  const e = data?.edge;
  const b = e?.benchmark;
  if (!b)
    return (
      <>
        {head}
        <Callout tone="warning">results/edge_benchmark.json is not available.</Callout>
      </>
    );
  const rows = RUNS.filter((r) => b[r.key]).map((r) => ({ ...r, ...b[r.key] }));
  const sp = (a: string, c: string) => (b[a] && b[c] ? b[a].latency_ms_mean / b[c].latency_ms_mean : null);
  const par = e.cpp_parity ?? b.python_cpp_parity;
  const host = b.python_host ?? {};
  return (
    <>
      {head}
      <div className="stack-lg">
        <div className="row">
          <Badge tone="warning">Synthetic benchmark tiles</Badge>
          <Badge>Previously reported · results/edge_benchmark.json</Badge>
          <Badge>Model provenance: {b.provenance}</Badge>
        </div>
        <Callout tone="warning" title="Latency is the result here, not accuracy">
          These timings were measured with the synthetic smoke-test model on synthetic tiles, where every build scores AUC 1.0 because the task is trivial. That accuracy says nothing about pathology performance. PyTorch latency was not measured.
        </Callout>
        <div className="grid cols-4">
          <Metric index={0} label="INT8 speed-up · Python" value={sp("python_fp32", "python_int8")} format={(n) => `${n.toFixed(2)}×`} foot="mean FP32 latency ÷ mean INT8 latency" term="Quantization" tone="teal" />
          <Metric index={1} label="INT8 speed-up · C++" value={sp("cpp_fp32", "cpp_int8")} format={(n) => `${n.toFixed(2)}×`} foot="same ratio, C++ runs" tone="teal" />
          <Metric index={2} label="Python vs C++ · FP32" value={par?.cpp_vs_python_fp32?.max_abs_diff ?? null} format={(n) => n.toExponential(2)} foot={`max |Δ probability| over ${par?.n_tiles ?? "?"} tiles`} />
          <Metric index={3} label="Python vs C++ · INT8" value={par?.cpp_vs_python_int8?.max_abs_diff ?? null} format={(n) => n.toExponential(2)} foot="identical models and tiles" />
        </div>
        <div className="grid cols-2" style={{ alignItems: "start" }}>
          <Card title="Mean latency per patch" sub="Lower is faster · batch size 1">
            <HBars ariaLabel="Mean latency per runtime" rows={rows.map((r) => ({ label: r.label, value: r.latency_ms_mean, color: r.color }))} format={(v) => `${v.toFixed(2)} ms`} />
          </Card>
          <Card title="Throughput" sub="Higher is better">
            <HBars ariaLabel="Throughput per runtime" rows={rows.map((r) => ({ label: r.label, value: r.throughput_tiles_per_s, color: r.color }))} format={(v) => `${v.toFixed(1)} patches/s`} />
          </Card>
        </div>
        <Card title="All measurements">
          <DataTable<any>
            caption="Edge benchmark results"
            rows={rows}
            columns={[
              { key: "label", label: "Runtime", render: (r) => r.label },
              { key: "mean", label: "Mean (ms)", align: "right", render: (r) => fmtNum(r.latency_ms_mean, 2), sort: (r) => r.latency_ms_mean },
              { key: "p50", label: "p50 (ms)", align: "right", render: (r) => fmtNum(r.latency_ms_p50, 2) },
              { key: "p95", label: "p95 (ms)", align: "right", render: (r) => fmtNum(r.latency_ms_p95, 2) },
              { key: "tp", label: "Patches/s", align: "right", render: (r) => fmtNum(r.throughput_tiles_per_s, 1), sort: (r) => r.throughput_tiles_per_s },
              { key: "n", label: "Tiles", align: "right", render: (r) => r.n },
            ]}
          />
        </Card>
        <div className="grid cols-2">
          <Card title="Test conditions">
            <KV
              items={[
                ["Python host", `${host.platform ?? "—"}`],
                ["CPU", host.processor ?? "—"],
                ["ONNX Runtime (Python)", host.onnxruntime ?? "—"],
                ["C++ environment", "WSL2 Ubuntu on the same machine"],
                ["Batch size", "1 (sequential loop, from scripts/benchmark_edge.py)"],
                ["Threads", "Python: ORT default; C++: --threads default 4 (run arguments not recorded)"],
                ["Benchmark data", "Synthetic test split: 60 tiles (Python), class-balanced 32-tile subset (C++)"],
              ]}
            />
          </Card>
          <Card title="Export parity" sub={<>PyTorch vs <Term term="ONNX">ONNX</Term> (results/onnx_parity.json)</>}>
            {e.onnx_parity ? (
              <KV
                items={[
                  ["Max |Δ logit|", e.onnx_parity.max_abs_diff.toExponential(2)],
                  ["Mean |Δ logit|", e.onnx_parity.mean_abs_diff.toExponential(2)],
                  ["Inputs", e.onnx_parity.n_inputs],
                  ["Passed (< 1e-4)", e.onnx_parity["passed_1e-4"] ? "yes" : "no"],
                ]}
              />
            ) : (
              <p className="faint">Not available.</p>
            )}
            <p className="faint mt-2" style={{ fontSize: 12 }}>
              This file does not record which checkpoint it came from (scripts now write provenance). An 8.34e-7 parity for the real CAMELYON16 checkpoint was reported earlier but its artefact is not in the repository.
            </p>
          </Card>
        </div>
        <p className="faint" style={{ fontSize: 12 }}>{b.note} Latency depends on hardware, OS and thread settings; these numbers are not portable to other machines.</p>
      </div>
    </>
  );
}
