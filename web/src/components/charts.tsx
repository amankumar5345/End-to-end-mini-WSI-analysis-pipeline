// Small SVG charts. Only real data is plotted; callers render nothing when data is missing.
import { useMemo, useState, type CSSProperties, type ReactNode } from "react";

const W = 520;

function ticks(min: number, max: number, n = 5): number[] {
  if (max === min) return [min];
  const raw = (max - min) / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

const fmtTick = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(v % 1000 ? 1 : 0)}k` : Number.isInteger(v) ? String(v) : v.toFixed(2).replace(/0+$/, ""));

export interface Series {
  name: string;
  color: string;
  points: [number, number][];
  dashed?: boolean;
}

export function LineChart({
  series,
  height = 240,
  xLabel,
  yLabel,
  xDomain,
  yDomain,
  diagonal,
  markers,
  ariaLabel,
}: {
  series: Series[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  xDomain?: [number, number];
  yDomain?: [number, number];
  diagonal?: boolean;
  markers?: { x: number; label: string }[];
  ariaLabel: string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const pad = { l: 44, r: 12, t: 10, b: 34 };
  const all = series.flatMap((s) => s.points);
  const xs = xDomain ?? [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0]))];
  const ysRaw = yDomain ?? [Math.min(...all.map((p) => p[1])), Math.max(...all.map((p) => p[1]))];
  const ys: [number, number] = ysRaw[0] === ysRaw[1] ? [ysRaw[0] - 1, ysRaw[1] + 1] : [ysRaw[0], ysRaw[1]];
  const sx = (x: number) => pad.l + ((x - xs[0]) / (xs[1] - xs[0] || 1)) * (W - pad.l - pad.r);
  const sy = (y: number) => height - pad.b - ((y - ys[0]) / (ys[1] - ys[0] || 1)) * (height - pad.t - pad.b);
  const xt = ticks(xs[0], xs[1], 6);
  const yt = ticks(ys[0], ys[1], 4);
  const firstX = series[0]?.points.map((p) => p[0]) ?? [];
  return (
    <figure style={{ margin: 0 }}>
      <svg
        className="chart"
        viewBox={`0 0 ${W} ${height}`}
        width="100%"
        role="img"
        aria-label={ariaLabel}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const x = ((e.clientX - r.left) / r.width) * W;
          if (!firstX.length) return;
          let best = 0;
          firstX.forEach((v, i) => {
            if (Math.abs(sx(v) - x) < Math.abs(sx(firstX[best]) - x)) best = i;
          });
          setHover(best);
        }}
      >
        {yt.map((v) => (
          <g key={"y" + v}>
            <line className="gridline" x1={pad.l} x2={W - pad.r} y1={sy(v)} y2={sy(v)} />
            <text x={pad.l - 6} y={sy(v) + 3} textAnchor="end">
              {fmtTick(v)}
            </text>
          </g>
        ))}
        {xt.map((v) => (
          <text key={"x" + v} x={sx(v)} y={height - pad.b + 14} textAnchor="middle">
            {fmtTick(v)}
          </text>
        ))}
        <g className="axis">
          <line x1={pad.l} x2={W - pad.r} y1={height - pad.b} y2={height - pad.b} />
          <line x1={pad.l} x2={pad.l} y1={pad.t} y2={height - pad.b} />
        </g>
        {diagonal && <line x1={sx(xs[0])} y1={sy(ys[0])} x2={sx(xs[1])} y2={sy(ys[1])} stroke="var(--text-3)" strokeDasharray="4 4" />}
        {markers?.map((m) => (
          <g key={m.label}>
            <line x1={sx(m.x)} x2={sx(m.x)} y1={pad.t} y2={height - pad.b} stroke="var(--warning)" strokeDasharray="3 3" />
            <text x={sx(m.x) + 4} y={pad.t + 10} style={{ fill: "var(--warning)" }}>
              {m.label}
            </text>
          </g>
        ))}
        {series.map((s) => {
          const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join("");
          return (
            <path
              key={s.name}
              className="series draw"
              d={d}
              stroke={s.color}
              strokeDasharray={s.dashed ? "5 4" : undefined}
              style={{ "--len": 3000, animation: s.dashed ? "none" : undefined, strokeDashoffset: s.dashed ? 0 : undefined } as CSSProperties}
            />
          );
        })}
        {hover !== null &&
          series.map((s) =>
            s.points[hover] ? <circle key={s.name} cx={sx(s.points[hover][0])} cy={sy(s.points[hover][1])} r={3.5} fill={s.color} /> : null,
          )}
        {xLabel && (
          <text x={(W + pad.l) / 2} y={height - 4} textAnchor="middle">
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text transform={`translate(11 ${(height - pad.b) / 2}) rotate(-90)`} textAnchor="middle">
            {yLabel}
          </text>
        )}
      </svg>
      <figcaption className="chart-legend">
        {series.map((s) => (
          <span key={s.name}>
            <i style={{ background: s.color }} />
            {s.name}
            {hover !== null && s.points[hover] && <b className="num"> {s.points[hover][1].toFixed(4)}</b>}
          </span>
        ))}
        {hover !== null && firstX[hover] !== undefined && <span className="faint num">x = {fmtTick(firstX[hover])}</span>}
      </figcaption>
    </figure>
  );
}

export function HBars({ rows, max, format, ariaLabel }: { rows: { label: ReactNode; value: number; color?: string; note?: ReactNode }[]; max?: number; format: (v: number) => string; ariaLabel: string }) {
  const m = max ?? Math.max(...rows.map((r) => r.value), 1e-9);
  return (
    <div role="img" aria-label={ariaLabel} className="stack" style={{ gap: 10 }}>
      {rows.map((r, i) => (
        <div key={i}>
          <div className="row between" style={{ fontSize: 12.5, marginBottom: 4 }}>
            <span>{r.label}</span>
            <span className="num muted">
              {format(r.value)} {r.note}
            </span>
          </div>
          <svg className="chart" viewBox="0 0 100 8" width="100%" height="10" preserveAspectRatio="none" aria-hidden="true">
            <rect x="0" y="0" width="100" height="8" rx="4" fill="var(--surface-2)" />
            <rect className="hbar" x="0" y="0" width={Math.max(0.5, (r.value / m) * 100)} height="8" rx="4" fill={r.color ?? "var(--accent)"} style={{ animationDelay: `${i * 60}ms` }} />
          </svg>
        </div>
      ))}
    </div>
  );
}

export function Histogram({
  values,
  bins = 30,
  threshold,
  thresholdSide = "min",
  height = 150,
  log,
  label,
  color = "var(--accent)",
}: {
  values: number[];
  bins?: number;
  threshold?: number;
  thresholdSide?: "min" | "max";
  height?: number;
  log?: boolean;
  label: string;
  color?: string;
}) {
  const tf = (v: number) => (log ? Math.log10(Math.max(v, 1e-6)) : v);
  const data = useMemo(() => {
    const vs = values.filter((v) => Number.isFinite(v)).map(tf);
    if (!vs.length) return null;
    let lo = Math.min(...vs);
    let hi = Math.max(...vs);
    if (threshold !== undefined) {
      lo = Math.min(lo, tf(threshold));
      hi = Math.max(hi, tf(threshold));
    }
    if (lo === hi) hi = lo + 1;
    const counts = new Array(bins).fill(0);
    vs.forEach((v) => counts[Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins))]++);
    return { lo, hi, counts, n: vs.length };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [values, bins, threshold, log]);
  if (!data) return <p className="faint">No values.</p>;
  const pad = { l: 8, r: 8, t: 8, b: 22 };
  const maxC = Math.max(...data.counts);
  const bw = (W - pad.l - pad.r) / bins;
  const sx = (v: number) => pad.l + ((v - data.lo) / (data.hi - data.lo)) * (W - pad.l - pad.r);
  const tx = threshold !== undefined ? sx(tf(threshold)) : null;
  const inv = (v: number) => (log ? Math.pow(10, v) : v);
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${height}`} width="100%" role="img" aria-label={`${label}: histogram of ${data.n} patches${threshold !== undefined ? `, threshold ${threshold}` : ""}`}>
      {data.counts.map((c, i) => {
        const h = maxC ? (c / maxC) * (height - pad.t - pad.b) : 0;
        const x0 = pad.l + i * bw;
        const centre = data.lo + ((i + 0.5) / bins) * (data.hi - data.lo);
        const rejected = threshold !== undefined && (thresholdSide === "min" ? centre < tf(threshold) : centre > tf(threshold));
        return (
          <rect
            key={i}
            className="bar"
            x={x0 + 1}
            y={height - pad.b - h}
            width={Math.max(1, bw - 2)}
            height={h}
            rx={2}
            fill={rejected ? "var(--error)" : color}
            opacity={rejected ? 0.75 : 0.9}
            style={{ animationDelay: `${i * 12}ms` }}
          >
            <title>{`${c} patches`}</title>
          </rect>
        );
      })}
      <line x1={pad.l} x2={W - pad.r} y1={height - pad.b} y2={height - pad.b} stroke="var(--border-strong)" />
      <text x={pad.l} y={height - 6}>
        {fmtTick(+inv(data.lo).toPrecision(3))}
      </text>
      <text x={W - pad.r} y={height - 6} textAnchor="end">
        {fmtTick(+inv(data.hi).toPrecision(3))}
        {log ? " (log)" : ""}
      </text>
      {tx !== null && (
        <g>
          <line x1={tx} x2={tx} y1={pad.t} y2={height - pad.b} stroke="var(--warning)" strokeWidth={2} />
          <text x={tx + 4} y={pad.t + 10} style={{ fill: "var(--warning)" }}>
            threshold
          </text>
        </g>
      )}
    </svg>
  );
}

export function ConfusionMatrix({ tn, fp, fn, tp }: { tn: number; fp: number; fn: number; tp: number }) {
  const max = Math.max(tn, fp, fn, tp);
  const cell = (v: number, label: string, good: boolean) => (
    <div
      className="cm-cell"
      style={{
        background: `color-mix(in srgb, ${good ? "var(--accent)" : "var(--error)"} ${Math.round(12 + (v / max) * 48)}%, var(--surface-2))`,
      }}
    >
      <b>{v.toLocaleString("en-US")}</b>
      <span>{label}</span>
    </div>
  );
  return (
    <div className="cm" role="table" aria-label="Confusion matrix">
      <div />
      <div className="cm-head">Predicted normal</div>
      <div className="cm-head">Predicted tumour</div>
      <div className="cm-head" style={{ writingMode: "vertical-rl", transform: "rotate(180deg)" }}>
        Labelled normal
      </div>
      {cell(tn, "true negative", true)}
      {cell(fp, "false positive", false)}
      <div className="cm-head" style={{ writingMode: "vertical-rl", transform: "rotate(180deg)" }}>
        Labelled tumour
      </div>
      {cell(fn, "false negative", false)}
      {cell(tp, "true positive", true)}
    </div>
  );
}

export function Sparkbars({ values, color = "var(--accent-2)", ariaLabel }: { values: number[]; color?: string; ariaLabel: string }) {
  const max = Math.max(...values, 1e-9);
  return (
    <svg className="chart" viewBox={`0 0 ${values.length * 6} 24`} width="100%" height="28" role="img" aria-label={ariaLabel} preserveAspectRatio="none">
      {values.map((v, i) => (
        <rect key={i} className="bar" x={i * 6} y={24 - (v / max) * 24} width={4} height={(v / max) * 24} rx={1} fill={color} style={{ animationDelay: `${i * 8}ms` }} />
      ))}
    </svg>
  );
}
