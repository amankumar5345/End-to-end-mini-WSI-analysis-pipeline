import { urls, type SlideMeta, type Tile } from "../lib/api";
import { extentOf } from "../lib/overlays";
import { fmtInt, fmtNum, fmtPct, REASON_LABELS } from "../lib/format";
import { Badge, KV } from "./ui";

export function PatchTooltip({ tile, threshold }: { tile: Tile; threshold?: number | null }) {
  return (
    <div className="stack" style={{ gap: 4 }}>
      <div className="row between">
        <strong className="mono" style={{ fontSize: 11 }}>
          ({fmtInt(tile.x)}, {fmtInt(tile.y)})
        </strong>
        {tile.passed ? <Badge tone="success">QC pass</Badge> : <Badge tone="error">QC reject</Badge>}
      </div>
      {tile.prob !== null ? (
        <span>
          Model score <b className="num">{tile.prob.toFixed(3)}</b>
          {threshold !== undefined && threshold !== null && <span className="faint"> {tile.prob >= threshold ? "≥" : "<"} {threshold.toFixed(3)}</span>}
        </span>
      ) : (
        <span className="faint">{tile.passed ? "Not scored" : "Not scored (rejected by QC)"}</span>
      )}
      {!tile.passed && <span className="faint">{tile.reasons.split("|").map((r) => REASON_LABELS[r] ?? r).join(", ")}</span>}
      <span className="faint">Tissue {fmtPct(tile.tissue_fraction, 0)}</span>
    </div>
  );
}

export function PatchInspector({ aid, tile, index, slide, threshold }: { aid: string; tile: Tile; index: number; slide: SlideMeta; threshold?: number | null }) {
  const ext = extentOf(tile, slide);
  return (
    <div className="stack">
      <img src={urls.patch(aid, index)} alt={`Patch at ${tile.x}, ${tile.y}`} style={{ width: "100%", borderRadius: 8, border: "1px solid var(--border)", aspectRatio: "1", objectFit: "cover" }} />
      <div className="row">
        {tile.passed ? <Badge tone="success">QC passed</Badge> : <Badge tone="error">QC rejected</Badge>}
        {tile.prob !== null && (
          <Badge tone={threshold !== null && threshold !== undefined && tile.prob >= threshold ? "warning" : "accent"}>score {tile.prob.toFixed(3)}</Badge>
        )}
      </div>
      {!tile.passed && <p className="muted" style={{ fontSize: 12.5 }}>Rejected for: {tile.reasons.split("|").map((r) => REASON_LABELS[r] ?? r).join(", ")}</p>}
      <KV
        items={[
          ["Level-0 x, y", `${fmtInt(tile.x)}, ${fmtInt(tile.y)}`],
          ["Footprint", `${fmtInt(ext)} px · ${slide.mpp ? fmtNum((ext * slide.mpp) / 1000, 3) + " mm" : "?"}`],
          ["Patch size", `${tile.size} px (read ${tile.read_size} px @ level ${tile.level})`],
          ["Resolution", `${fmtNum(tile.mpp, 3)} µm/px`],
          ["Tissue coverage", fmtPct(tile.tissue_fraction)],
          ["Laplacian var.", fmtNum(tile.lap_var, 1)],
          ["Tenengrad", fmtNum(tile.tenengrad, 0)],
          ["FFT HF ratio", fmtNum(tile.fft_hf_ratio, 4)],
          ["Grey std", fmtNum(tile.gray_std, 1)],
          ["Ink fraction", fmtPct(tile.ink_fraction, 2)],
          ["Fold fraction", fmtPct(tile.fold_fraction, 2)],
        ]}
      />
    </div>
  );
}
