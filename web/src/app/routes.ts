import { useEffect, useState } from "react";
import type { IconName } from "../components/icons";

export interface RouteDef {
  path: string;
  title: string;
  group: "Workspace" | "Image Processing" | "Artificial Intelligence" | "Resources";
  icon: IconName;
}

export const ROUTES: RouteDef[] = [
  { path: "overview", title: "Overview", group: "Workspace", icon: "overview" },
  { path: "new", title: "New Analysis", group: "Workspace", icon: "plus" },
  { path: "explorer", title: "Slide Explorer", group: "Workspace", icon: "microscope" },
  { path: "results", title: "Analysis Results", group: "Workspace", icon: "results" },
  { path: "tissue", title: "Tissue Detection", group: "Image Processing", icon: "tissue" },
  { path: "patches", title: "Patch Extraction", group: "Image Processing", icon: "grid" },
  { path: "qc", title: "Quality Control", group: "Image Processing", icon: "shield" },
  { path: "stain", title: "Stain Normalization", group: "Image Processing", icon: "palette" },
  { path: "inference", title: "Model Inference", group: "Artificial Intelligence", icon: "cpu" },
  { path: "heatmap", title: "Probability Heatmap", group: "Artificial Intelligence", icon: "heat" },
  { path: "performance", title: "Model Performance", group: "Artificial Intelligence", icon: "chart" },
  { path: "edge", title: "Edge Benchmark", group: "Artificial Intelligence", icon: "gauge" },
  { path: "datasets", title: "Dataset Explorer", group: "Resources", icon: "database" },
  { path: "learn", title: "Pipeline Documentation", group: "Resources", icon: "book" },
  { path: "settings", title: "Settings", group: "Resources", icon: "settings" },
];

const current = () => {
  const h = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  return ROUTES.some((r) => r.path === h) ? h : "overview";
};

export function useRoute(): string {
  const [route, setRoute] = useState(current);
  useEffect(() => {
    const on = () => {
      setRoute(current());
      window.scrollTo({ top: 0 });
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

export const go = (path: string) => {
  window.location.hash = "/" + path;
};
export const href = (path: string) => "#/" + path;
