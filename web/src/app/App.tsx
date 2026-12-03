import { useEffect, useState, type ReactNode } from "react";
import { Icon, LogoMark } from "../components/icons";
import { Badge, Toasts, Tooltip } from "../components/ui";
import { DatasetsPage } from "../pages/Datasets";
import { EdgePage } from "../pages/Edge";
import { ExplorerPage } from "../pages/Explorer";
import { HeatmapPage } from "../pages/Heatmap";
import { InferencePage } from "../pages/Inference";
import { LearnPage } from "../pages/Learn";
import { NewAnalysisPage } from "../pages/NewAnalysis";
import { OverviewPage } from "../pages/Overview";
import { PatchesPage } from "../pages/Patches";
import { PerformancePage } from "../pages/Performance";
import { QcPage } from "../pages/Qc";
import { ResultsPage } from "../pages/Results";
import { SettingsPage } from "../pages/Settings";
import { StainPage } from "../pages/Stain";
import { TissuePage } from "../pages/Tissue";
import { ROUTES, useRoute } from "./routes";
import { useStore } from "./store";

const REPO = "https://github.com/amankumar5345/End-to-end-mini-WSI-analysis-pipeline";

const PAGES: Record<string, () => ReactNode> = {
  overview: OverviewPage,
  new: NewAnalysisPage,
  explorer: ExplorerPage,
  results: ResultsPage,
  tissue: TissuePage,
  patches: PatchesPage,
  qc: QcPage,
  stain: StainPage,
  inference: InferencePage,
  heatmap: HeatmapPage,
  performance: PerformancePage,
  edge: EdgePage,
  datasets: DatasetsPage,
  learn: LearnPage,
  settings: SettingsPage,
};

function Sidebar({ route, onNavigate }: { route: string; onNavigate: () => void }) {
  const { collapsed, setCollapsed, theme, setTheme, system } = useStore();
  const groups = [...new Set(ROUTES.map((r) => r.group))];
  return (
    <aside className="sidebar" aria-label="Main navigation">
      <div className="brand">
        <LogoMark />
        <div className="brand-text">
          <div className="brand-name">PathoLens AI</div>
          <div className="brand-sub">WSI intelligence · wsipipe</div>
        </div>
      </div>
      <nav className="nav">
        {groups.map((g) => (
          <div className="nav-group" key={g}>
            <div className="nav-group-label">{g}</div>
            {ROUTES.filter((r) => r.group === g).map((r) => {
              const link = (
                <a key={r.path} href={`#/${r.path}`} className="nav-item" aria-current={route === r.path ? "page" : undefined} onClick={onNavigate}>
                  <Icon name={r.icon} size={17} />
                  <span className="nav-label">{r.title}</span>
                </a>
              );
              return collapsed ? (
                <Tooltip key={r.path} content={r.title} side="right">
                  {link}
                </Tooltip>
              ) : (
                link
              );
            })}
          </div>
        ))}
      </nav>
      <div className="sidebar-foot">
        <button type="button" className="nav-item" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
          <Icon name={theme === "dark" ? "sun" : "moon"} size={17} />
          <span className="nav-label">{theme === "dark" ? "Light theme" : "Dark theme"}</span>
        </button>
        <a className="nav-item" href={REPO} target="_blank" rel="noreferrer noopener">
          <Icon name="github" size={17} />
          <span className="nav-label">Repository</span>
        </a>
        <button type="button" className="nav-item collapse-btn" onClick={() => setCollapsed(!collapsed)} aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} aria-expanded={!collapsed}>
          <Icon name={collapsed ? "chevronRight" : "chevronLeft"} size={17} />
          <span className="nav-label">Collapse</span>
        </button>
        <div className="sidebar-foot-text">v{system?.version ?? "…"} · research use only</div>
      </div>
    </aside>
  );
}

function Topbar({ route, onMenu }: { route: string; onMenu: () => void }) {
  const { slide, analysis, models, defaultModel, systemError } = useStore();
  const def = ROUTES.find((r) => r.path === route)!;
  const model = models?.find((m) => m.key === defaultModel);
  return (
    <header className="topbar">
      <button type="button" className="btn btn-ghost icon-btn mobile-nav-btn" onClick={onMenu} aria-label="Open navigation">
        <Icon name="menu" />
      </button>
      <nav className="crumbs" aria-label="Breadcrumb">
        <span className="crumb-parent">{def.group}</span>
        <Icon name="chevronRight" size={13} className="crumb-parent" />
        <strong aria-current="page">{def.title}</strong>
      </nav>
      <div className="topbar-spacer" />
      <div className="topbar-chips">
        {systemError ? (
          <Badge tone="error" dot>
            API offline
          </Badge>
        ) : null}
        {slide && (
          <span className="hide-sm">
            <Badge>
              <Icon name="microscope" size={12} /> <span className="mono" style={{ maxWidth: 180, overflow: "hidden", textOverflow: "ellipsis" }}>{slide.name}</span>
            </Badge>
          </span>
        )}
        {analysis && (
          <Badge tone={analysis.status === "completed" ? "success" : analysis.status === "failed" ? "error" : analysis.status === "running" || analysis.status === "queued" ? "teal" : "warning"} dot pulse={analysis.status === "running"}>
            {analysis.status === "running" ? "Analysing" : analysis.status[0].toUpperCase() + analysis.status.slice(1)}
          </Badge>
        )}
        <span className="hide-sm">
          {models === null ? null : model ? (
            <Tooltip content={`${model.arch} · ${model.runtime} · provenance ${model.provenance}`}>
              <Badge tone="accent">
                <Icon name="cpu" size={12} /> ONNX {model.precision} · CPU
              </Badge>
            </Tooltip>
          ) : (
            <Tooltip content="No real CAMELYON16 model in weights/. Preprocessing works; inference is disabled.">
              <Badge tone="warning">
                <Icon name="cpu" size={12} /> No model
              </Badge>
            </Tooltip>
          )}
        </span>
        <Tooltip content="Research and educational prototype. Not a medical device. Not for diagnosis or patient care.">
          <Badge tone="warning">Research only</Badge>
        </Tooltip>
        <a className="btn btn-ghost icon-btn" href="#/learn" aria-label="Help and pipeline documentation" title="Help">
          <Icon name="info" />
        </a>
      </div>
    </header>
  );
}

export function App() {
  const route = useRoute();
  const { collapsed } = useStore();
  const [mobileOpen, setMobileOpen] = useState(false);
  useEffect(() => {
    const def = ROUTES.find((r) => r.path === route);
    document.title = `${def?.title ?? "PathoLens"} · PathoLens AI`;
  }, [route]);
  const Page = PAGES[route] ?? OverviewPage;
  return (
    <div className="shell" data-collapsed={collapsed} data-mobile-open={mobileOpen}>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <Sidebar route={route} onNavigate={() => setMobileOpen(false)} />
      <div className="scrim" onClick={() => setMobileOpen(false)} aria-hidden="true" />
      <div className="main">
        <Topbar route={route} onMenu={() => setMobileOpen(true)} />
        <main id="main" key={route} className={`page ${["explorer", "heatmap"].includes(route) ? "page-wide" : ""}`} tabIndex={-1}>
          <Page />
        </main>
        <footer className="disclaimer-bar">
          PathoLens AI is a research and educational prototype built on the open-source <span className="mono">wsipipe</span> engine. It is not a medical device, has not been clinically validated, and must not be used for diagnosis, triage, treatment decisions or patient care.
        </footer>
      </div>
      <Toasts />
    </div>
  );
}
