import { useState } from "react";
import { useStore } from "../app/store";
import { Card, KV, PageHead, Segmented, Toggle } from "../components/ui";

export function SettingsPage() {
  const { theme, setTheme, explain, setExplain, collapsed, setCollapsed, system } = useStore();
  const [reduced, setReduced] = useState(document.documentElement.dataset.motion === "reduced");
  const d = system?.pipeline_defaults;
  return (
    <>
      <PageHead eyebrow="Resources" title="Settings" lede={<p className="page-lede">Preferences are stored in this browser only.</p>} />
      <div className="grid cols-2" style={{ alignItems: "start" }}>
        <Card title="Appearance">
          <div className="stack">
            <div className="row between">
              <span>Theme</span>
              <Segmented label="Theme" value={theme} onChange={setTheme} options={[{ id: "dark", label: "Dark" }, { id: "light", label: "Light" }]} />
            </div>
            <div className="row between">
              <span>Explanations</span>
              <Segmented label="Explanation level" value={explain} onChange={setExplain} options={[{ id: "simple", label: "Simple" }, { id: "technical", label: "Technical" }]} />
            </div>
            <Toggle
              label="Reduce motion (also follows your operating-system setting)"
              checked={reduced}
              onChange={(v) => {
                setReduced(v);
                if (v) document.documentElement.dataset.motion = "reduced";
                else delete document.documentElement.dataset.motion;
                try {
                  localStorage.setItem("patholens.motion", JSON.stringify(v ? "reduced" : "full"));
                } catch {
                  /* ignore */
                }
              }}
            />
            <Toggle label="Collapse the sidebar" checked={collapsed} onChange={setCollapsed} />
          </div>
        </Card>
        <Card title="Server" sub="Read from /api/system">
          {system ? (
            <KV
              items={[
                ["PathoLens", `v${system.version} · engine ${system.engine}`],
                ["Python", system.python],
                ["Platform", system.platform],
                ["OpenSlide", system.openslide.available ? `available${system.openslide.version ? " · " + system.openslide.version : ""}` : `missing (${system.openslide.error})`],
                ["ONNX Runtime", system.onnxruntime.available ? system.onnxruntime.version : "missing"],
                ["Upload limit", `${system.max_upload_mb} MB`],
                ["Patch limit", `${system.max_tiles_default} default · ${system.max_tiles_limit} max`],
                ["Formats", system.supported_formats.join(", ")],
              ]}
            />
          ) : (
            <p className="faint">Server information unavailable.</p>
          )}
        </Card>
        {d && (
          <Card title="Pipeline defaults" sub="configs/default.yaml (server-side, read-only here)">
            <KV
              items={[
                ["Target resolution", `${d.target_mpp} µm/px`],
                ["Patch size", `${d.tile_size_px} px`],
                ["Min tissue per patch", `${d.tissue_threshold * 100}%`],
                ["Stain method", d.stain_method],
                ["Random seed", d.seed],
                ...Object.entries(d.qc_thresholds).map(([k, v]) => [k, String(v)] as [string, string]),
              ]}
            />
          </Card>
        )}
      </div>
    </>
  );
}
