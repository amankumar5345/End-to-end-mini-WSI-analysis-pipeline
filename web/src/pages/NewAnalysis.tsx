import { useEffect, useRef, useState } from "react";
import { go } from "../app/routes";
import { useStore } from "../app/store";
import { Icon } from "../components/icons";
import { ANALYSIS_STAGES, PipelineFlow } from "../components/pipeline";
import { Badge, Button, Callout, Card, ErrorState, Explain, KV, PageHead, Progress, Segmented, Select, Skeleton, Slider, StatusBadge, Toggle } from "../components/ui";
import { api, ApiError, uploadSlide, urls, type Sample } from "../lib/api";
import { fmtBytes, fmtDims, fmtInt, fmtPct } from "../lib/format";
import { useAsync } from "../lib/hooks";

function SlideCard() {
  const { slide, setSlide, running } = useStore();
  if (!slide) return null;
  return (
    <Card index={0} title="Selected slide" sub={slide.source === "upload" ? "Uploaded in this session" : slide.source === "bundled" ? "Bundled sample" : "Local sample"} action={<Badge tone="success" dot>Ready</Badge>}>
      <div className="grid cols-2" style={{ alignItems: "start" }}>
        <img src={urls.thumbnail(slide.id, 512)} alt={`Overview of ${slide.name}`} style={{ width: "100%", maxHeight: 340, objectFit: "contain", borderRadius: 8, border: "1px solid var(--border)", background: "var(--viewer-bg)" }} />
        <div className="stack">
          <KV
            items={[
              ["Name", slide.name],
              ["Scanner / vendor", slide.vendor ?? "unknown"],
              ["Dimensions", fmtDims(slide.width, slide.height) + " px"],
              ["Pyramid levels", slide.levels.length],
              ["Microns / pixel", slide.mpp ? `${slide.mpp.toFixed(4)}${slide.mpp_assumed ? " (assumed)" : ""}` : "missing"],
              ["Magnification", slide.objective_power ? `${slide.objective_power}×` : "not recorded"],
              ["File size", fmtBytes(slide.size_bytes)],
              ["Format", slide.format.toUpperCase()],
            ]}
          />
          <div className="row">
            <a className="btn btn-sm" href="#/explorer">
              <Icon name="microscope" size={15} /> Open in viewer
            </a>
            <Button size="sm" variant="ghost" onClick={() => setSlide(null)} disabled={running}>
              Change slide
            </Button>
          </div>
        </div>
      </div>
      {slide.mpp_assumed && (
        <div className="mt-4">
          <Callout tone="warning">Plain images carry no scanner metadata. 0.5 µm/pixel (20×) is assumed, so physical sizes are approximate.</Callout>
        </div>
      )}
    </Card>
  );
}

function Upload() {
  const { setSlide, system } = useStore();
  const [drag, setDrag] = useState(false);
  const [state, setState] = useState<{ file: File; loaded: number; abort: () => void } | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const formats = system?.supported_formats ?? ["svs", "tif", "tiff", "ndpi", "png", "jpg"];

  const start = (file: File) => {
    setError(null);
    const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
    if (!formats.includes(ext)) {
      setError(new ApiError(415, { code: "unsupported_format", title: "Unsupported file type", detail: `.${ext} files cannot be analysed.`, hint: `Use one of: ${formats.map((f) => "." + f).join(", ")}.` }));
      return;
    }
    const limit = (system?.max_upload_mb ?? 2048) * 1024 * 1024;
    if (file.size > limit) {
      setError(new ApiError(413, { code: "too_large", title: "File too large", detail: `${fmtBytes(file.size)} exceeds the ${fmtBytes(limit)} upload limit.`, hint: "Raise PATHOLENS_MAX_UPLOAD_MB or place the file in data/raw/openslide-sample/." }));
      return;
    }
    const up = uploadSlide(file, (loaded) => setState((s) => (s ? { ...s, loaded } : s)));
    setState({ file, loaded: 0, abort: up.abort });
    up.promise
      .then((meta) => {
        setSlide(meta);
        setState(null);
      })
      .catch((e: ApiError) => {
        setState(null);
        if (e.body.code !== "aborted") setError(e);
      });
  };

  return (
    <div className="stack">
      <div
        className="dropzone"
        data-drag={drag}
        role="button"
        tabIndex={0}
        aria-label="Upload a slide: drop a file here or press Enter to browse"
        onClick={() => !state && input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && !state && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          const f = e.dataTransfer.files[0];
          if (f && !state) start(f);
        }}
      >
        <span className="empty-icon" style={{ color: "var(--accent-2)" }}>
          <Icon name="upload" size={22} />
        </span>
        <strong style={{ color: "var(--text)" }}>Drop a slide here or click to browse</strong>
        <span style={{ fontSize: 12.5 }}>
          {formats.map((f) => f.toUpperCase()).join(" · ")} · up to {fmtBytes((system?.max_upload_mb ?? 2048) * 1024 * 1024)}
        </span>
        <input ref={input} type="file" hidden accept={formats.map((f) => "." + f).join(",")} onChange={(e) => e.target.files?.[0] && start(e.target.files[0])} />
      </div>
      {state && (
        <div className="card" style={{ padding: 12 }}>
          <div className="row between" style={{ marginBottom: 8 }}>
            <span className="mono" style={{ fontSize: 13 }}>{state.file.name}</span>
            <span className="row">
              <span className="num muted" style={{ fontSize: 12 }}>
                {fmtBytes(state.loaded)} / {fmtBytes(state.file.size)}
              </span>
              <Button size="sm" variant="ghost" icon="x" onClick={state.abort}>
                Cancel
              </Button>
            </span>
          </div>
          <Progress value={state.loaded / Math.max(1, state.file.size)} label="Upload progress" />
          {state.loaded >= state.file.size && <p className="faint mt-2" style={{ fontSize: 12 }}>Validating with OpenSlide…</p>}
        </div>
      )}
      {error && <ErrorState error={error} />}
      <p className="faint" style={{ fontSize: 12 }}>
        Files stay on this server (temporary upload folder) and are never sent to third parties. Use public research images; do not upload patient-identifiable data.
      </p>
    </div>
  );
}

function SampleGallery() {
  const { setSlide, toast } = useStore();
  const samples = useAsync(() => api.samples(), []);
  const [busy, setBusy] = useState<string | null>(null);
  const open = async (s: Sample) => {
    setBusy(s.name);
    try {
      setSlide(await api.openSample(s.name));
    } catch (e) {
      const err = e as ApiError;
      toast({ kind: "error", title: err.body.title, body: [err.body.detail, err.body.hint].filter(Boolean).join(" ") });
    } finally {
      setBusy(null);
    }
  };
  if (samples.error) return <ErrorState error={samples.error} onRetry={samples.retry} />;
  if (!samples.data)
    return (
      <div className="grid cols-3">
        {[0, 1, 2].map((i) => (
          <Skeleton key={i} h={200} />
        ))}
      </div>
    );
  return (
    <div className="grid cols-3">
      {samples.data.map((s, i) => {
        const sv = s.survey;
        return (
          <Card key={s.name} index={i} hover={s.available}>
            <div className="sample" aria-disabled={!s.available}>
              <div className="row between">
                <strong>{s.title}</strong>
                <Badge tone={s.status === "remote" ? "default" : "success"}>{s.status === "bundled" ? "Bundled" : s.status === "local" ? "Downloaded" : "Remote"}</Badge>
              </div>
              <KV
                items={[
                  ["Vendor", sv?.vendor ?? "—"],
                  ["Dimensions", sv ? fmtDims(Number(sv.width), Number(sv.height)) : "—"],
                  ["µm / pixel", sv?.mpp_x ?? "—"],
                  ["Magnification", sv?.objective_power ? `${sv.objective_power}×` : "—"],
                  ["File size", `${s.size_mb} MB`],
                ]}
              />
              <p className="faint" style={{ fontSize: 12 }}>{s.note}</p>
              {s.available ? (
                <Button variant="primary" size="sm" icon="play" onClick={() => open(s)} disabled={busy !== null}>
                  {busy === s.name ? "Opening…" : "Use this slide"}
                </Button>
              ) : s.download_command ? (
                <Button
                  size="sm"
                  icon="copy"
                  onClick={() => {
                    navigator.clipboard?.writeText(s.download_command!).then(
                      () => toast({ kind: "info", title: "Command copied", body: s.download_command! }),
                      () => toast({ kind: "info", title: "Run this command", body: s.download_command! }),
                    );
                  }}
                >
                  Copy download command
                </Button>
              ) : (
                <a className="btn btn-sm" href={s.url} target="_blank" rel="noreferrer noopener">
                  <Icon name="external" size={15} /> OpenSlide test data
                </a>
              )}
            </div>
          </Card>
        );
      })}
    </div>
  );
}

function RunPanel() {
  const { slide, analysis, system, models, defaultModel, startAnalysis, cancelAnalysis, running } = useStore();
  const [maxTiles, setMaxTiles] = useState(system?.max_tiles_default ?? 400);
  const [stain, setStain] = useState<"macenko" | "reinhard" | "none">("macenko");
  const [modelKey, setModelKey] = useState<string>("auto");
  const [infer, setInfer] = useState(true);
  const [tta, setTta] = useState(true);
  useEffect(() => {
    if (system) setMaxTiles(system.max_tiles_default);
  }, [system]);
  if (!slide) return null;
  const avail = (models ?? []).filter((m) => m.available);
  const chosen = modelKey === "auto" ? avail.find((m) => m.key === defaultModel) : avail.find((m) => m.key === modelKey);
  const current = analysis && analysis.slide.id === slide.id ? analysis : null;
  const limit = system?.max_tiles_limit ?? 3000;

  return (
    <Card index={1} title="Analysis settings" sub="Only settings that change the real pipeline are shown.">
      <div className="grid cols-2" style={{ gap: 20 }}>
        <div className="stack">
          <Slider
            label="Maximum patches to analyse"
            value={maxTiles}
            min={10}
            max={limit}
            step={10}
            onChange={setMaxTiles}
            format={fmtInt}
            hint="If the slide has more tissue patches, a reproducible random sample is analysed and the limitation is shown everywhere."
          />
          <div className="field">
            <span className="field-label">Stain normalization</span>
            <Segmented
              label="Stain normalization"
              value={stain}
              onChange={setStain}
              options={[
                { id: "macenko", label: "Macenko (trained with)" },
                { id: "reinhard", label: "Reinhard" },
                { id: "none", label: "None" },
              ]}
            />
          </div>
        </div>
        <div className="stack">
          <Toggle label="Run AI inference after quality control" checked={infer} onChange={setInfer} />
          <Select
            label="Model"
            value={modelKey}
            onChange={setModelKey}
            disabled={!infer}
            options={[
              { id: "auto", label: defaultModel ? `Automatic (real CAMELYON16 ${avail.find((m) => m.key === defaultModel)?.label})` : "Automatic (no real model found → inference skipped)" },
              ...avail.map((m) => ({ id: m.key, label: `${m.label} · ${m.is_real ? "CAMELYON16" : "⚠ " + m.provenance}` })),
            ]}
          />
          <Toggle label="4-view flip test-time augmentation (matches reported metrics)" checked={tta} onChange={setTta} disabled={!infer} />
          {infer && chosen?.is_synthetic && <Callout tone="warning">This model was trained on synthetic tiles. Its scores are meaningless for real tissue.</Callout>}
          {infer && !chosen && (
            <Callout tone="warning" title="No real model available">
              The pipeline will run tissue detection, patch extraction and QC, then skip inference. A synthetic model is never substituted. <a href="#/inference">How to add the model</a>
            </Callout>
          )}
        </div>
      </div>
      <div className="row mt-6" style={{ justifyContent: "space-between" }}>
        <div className="row">
          {current && <StatusBadge status={current.status} />}
          {current && <span className="faint mono" style={{ fontSize: 12 }}>run {current.id}</span>}
        </div>
        <div className="row">
          {running ? (
            <Button variant="danger" icon="stop" onClick={cancelAnalysis}>
              Cancel analysis
            </Button>
          ) : null}
          <Button
            variant="primary"
            size="lg"
            icon="play"
            disabled={running}
            onClick={() =>
              startAnalysis({
                max_tiles: maxTiles,
                stain_method: stain,
                model_key: infer && modelKey !== "auto" ? modelKey : null,
                run_inference: infer,
                tta,
              })
            }
          >
            {running ? "Analysis running…" : current ? "Run again" : "Start analysis"}
          </Button>
        </div>
      </div>
      {current && (
        <div className="mt-6 stack">
          <PipelineFlow infos={ANALYSIS_STAGES} stages={current.stages} />
          <div className="sr-only" aria-live="polite">
            {current.stages.filter((s) => s.status === "running").map((s) => `${s.title} running`).join(", ")}
          </div>
          {current.notices.map((n) => (
            <Callout key={n} tone="warning">{n}</Callout>
          ))}
          {current.error && <ErrorState error={{ body: current.error }} />}
          {current.status === "completed" && (
            <Callout tone="info" icon="check" title="Analysis complete">
              {fmtInt(current.summary.patches_extracted)} patches · {fmtPct(current.summary.qc_pass_rate)} passed QC · {current.summary.patches_scored ? `${fmtInt(current.summary.patches_scored)} scored by the model` : "no model scores"}.{" "}
              <a href="#/results" onClick={() => go("results")}>
                View results →
              </a>
            </Callout>
          )}
        </div>
      )}
    </Card>
  );
}

export function NewAnalysisPage() {
  const { slide } = useStore();
  return (
    <>
      <PageHead
        eyebrow="Workspace"
        title="New analysis"
        lede={
          <Explain
            simple="Choose a scanned slide — the small bundled sample is the quickest — then start the analysis. Each step's progress below comes from the server as the work actually happens."
            technical="Slides are validated with OpenSlide (or PIL for PNG/JPEG), registered server-side and processed by one background worker; stage events stream to the browser over Server-Sent Events."
          />
        }
      />
      <div className="stack-lg">
        {slide ? (
          <>
            <SlideCard />
            <RunPanel />
          </>
        ) : (
          <>
            <Card title="Upload a slide" sub="Your own whole slide image or a plain image tile">
              <Upload />
            </Card>
            <div>
              <h2 style={{ fontSize: "var(--text-xl)", marginBottom: 4 }}>Sample slides</h2>
              <p className="muted" style={{ marginBottom: 12, fontSize: 13 }}>
                Public OpenSlide test images. Metadata comes from the saved survey (results/survey_summary.csv). Large files are never downloaded automatically.
              </p>
              <SampleGallery />
            </div>
          </>
        )}
      </div>
    </>
  );
}
