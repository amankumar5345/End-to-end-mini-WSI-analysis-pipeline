import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app/App";
import { StoreProvider } from "./app/store";
import "./styles/app.css";

// Apply the saved theme before the first paint to avoid a flash.
try {
  const saved = localStorage.getItem("patholens.theme");
  const theme = saved ? JSON.parse(saved) : "dark";
  document.documentElement.dataset.theme = theme;
  const motion = localStorage.getItem("patholens.motion");
  if (motion && JSON.parse(motion) === "reduced") document.documentElement.dataset.motion = "reduced";
} catch {
  document.documentElement.dataset.theme = "dark";
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <StoreProvider>
      <App />
    </StoreProvider>
  </StrictMode>,
);
