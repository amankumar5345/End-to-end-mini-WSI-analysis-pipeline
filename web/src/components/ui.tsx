import {
  useEffect,
  useId,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { useStore } from "../app/store";
import { GLOSSARY } from "../content/glossary";
import type { ApiError, StageStatus } from "../lib/api";
import { Icon, type IconName } from "./icons";

export const prefersReducedMotion = () =>
  document.documentElement.dataset.motion === "reduced" ||
  (typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches);

/* ---------- Button ---------- */
type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "default" | "primary" | "ghost" | "danger";
  size?: "sm" | "md" | "lg";
  icon?: IconName;
  iconOnly?: boolean;
  label?: string;
};
export function Button({ variant = "default", size = "md", icon, iconOnly, label, className = "", children, ...rest }: BtnProps) {
  const cls = [
    "btn",
    variant !== "default" && `btn-${variant}`,
    size !== "md" && `btn-${size}`,
    iconOnly && "icon-btn",
    className,
  ]
    .filter(Boolean)
    .join(" ");
  return (
    <button type="button" className={cls} aria-label={iconOnly ? label : undefined} title={iconOnly ? label : undefined} {...rest}>
      {icon && <Icon name={icon} size={size === "sm" ? 15 : 17} />}
      {!iconOnly && children}
    </button>
  );
}

/* ---------- Card ---------- */
export function Card({
  title,
  sub,
  action,
  children,
  className = "",
  hover,
  index,
  flush,
  style,
}: {
  title?: ReactNode;
  sub?: ReactNode;
  action?: ReactNode;
  children?: ReactNode;
  className?: string;
  hover?: boolean;
  index?: number;
  flush?: boolean;
  style?: CSSProperties;
}) {
  return (
    <section
      className={["card", hover && "card-hover", index !== undefined && "enter", flush && "card-flush", className].filter(Boolean).join(" ")}
      style={{ ...(index !== undefined ? ({ "--i": index } as CSSProperties) : {}), ...style }}
    >
      {(title || action) && (
        <div className="card-head" style={flush ? { padding: "14px 16px 0" } : undefined}>
          <div>
            {title && <h2 className="card-title">{title}</h2>}
            {sub && <div className="card-sub">{sub}</div>}
          </div>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

/* ---------- Count-up number (animates from previous value) ---------- */
export function CountUp({ value, format, duration = 650 }: { value: number | null | undefined; format: (n: number) => string; duration?: number }) {
  const [shown, setShown] = useState<number | null>(value ?? null);
  const from = useRef<number>(0);
  useEffect(() => {
    if (value === null || value === undefined || Number.isNaN(value)) {
      setShown(null);
      return;
    }
    if (prefersReducedMotion()) {
      setShown(value);
      return;
    }
    const start = performance.now();
    const a = from.current;
    let raf = 0;
    const tick = (t: number) => {
      const p = Math.min(1, (t - start) / duration);
      const e = 1 - Math.pow(1 - p, 3);
      setShown(a + (value - a) * e);
      if (p < 1) raf = requestAnimationFrame(tick);
      else from.current = value;
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, duration]);
  return <>{shown === null ? "—" : format(shown)}</>;
}

/* ---------- Metric ---------- */
export function Metric({
  label,
  value,
  format,
  text,
  foot,
  term,
  index,
  tone,
}: {
  label: string;
  value?: number | null;
  format?: (n: number) => string;
  text?: ReactNode;
  foot?: ReactNode;
  term?: string;
  index?: number;
  tone?: "accent" | "teal" | "success" | "warning";
}) {
  const color = tone ? { accent: "var(--accent-hover)", teal: "var(--accent-2)", success: "var(--success)", warning: "var(--warning)" }[tone] : undefined;
  return (
    <Card index={index} className="metric">
      <div className="metric-label">
        {label}
        {term && <InfoTip term={term} />}
      </div>
      <div className="metric-value" style={{ color }}>
        {text !== undefined ? text : <CountUp value={value} format={format ?? ((n) => Math.round(n).toLocaleString("en-US"))} />}
      </div>
      {foot && <div className="metric-foot">{foot}</div>}
    </Card>
  );
}

/* ---------- Badges / status ---------- */
export function Badge({ tone = "default", children, dot, pulse }: { tone?: "default" | "accent" | "teal" | "success" | "warning" | "error"; children: ReactNode; dot?: boolean; pulse?: boolean }) {
  return (
    <span className={`badge ${tone !== "default" ? "badge-" + tone : ""}`}>
      {dot && <span className={`dot ${pulse ? "dot-pulse" : ""}`} />}
      {children}
    </span>
  );
}

const STATUS_TONE: Record<string, "default" | "accent" | "teal" | "success" | "warning" | "error"> = {
  pending: "default",
  queued: "default",
  running: "teal",
  completed: "success",
  failed: "error",
  skipped: "warning",
  cancelled: "warning",
};
const STATUS_LABEL: Record<string, string> = {
  pending: "Pending",
  queued: "Queued",
  running: "Running",
  completed: "Completed",
  failed: "Failed",
  skipped: "Skipped",
  cancelled: "Cancelled",
};
export function StatusBadge({ status }: { status: StageStatus | string }) {
  return (
    <Badge tone={STATUS_TONE[status] ?? "default"} dot pulse={status === "running"}>
      {STATUS_LABEL[status] ?? status}
    </Badge>
  );
}

/* ---------- Tooltip & glossary term ---------- */
export function Tooltip({ content, children, side }: { content: ReactNode; children: ReactNode; side?: "top" | "right" }) {
  const id = useId();
  return (
    <span className="tip">
      <span aria-describedby={id}>{children}</span>
      <span role="tooltip" id={id} className={`tip-bubble ${side === "right" ? "tip-right" : ""}`}>
        {content}
      </span>
    </span>
  );
}

function TermText({ term }: { term: string }) {
  const { explain } = useStore();
  const t = GLOSSARY[term];
  if (!t) return null;
  return (
    <>
      <strong style={{ display: "block", marginBottom: 2 }}>{term}</strong>
      {explain === "simple" ? t.simple : t.technical}
      <span className="faint" style={{ display: "block", marginTop: 4, fontSize: 11 }}>
        {explain === "simple" ? "Technical details: Settings → Explanations" : "Simple explanation: Settings → Explanations"}
      </span>
    </>
  );
}

export function Term({ term, children }: { term: string; children?: ReactNode }) {
  return (
    <Tooltip content={<TermText term={term} />}>
      <button type="button" className="term">
        {children ?? term}
      </button>
    </Tooltip>
  );
}

export function InfoTip({ term, text }: { term?: string; text?: ReactNode }) {
  return (
    <Tooltip content={term ? <TermText term={term} /> : text}>
      <button type="button" className="info-dot" aria-label={term ? `What is ${term}?` : "More information"}>
        i
      </button>
    </Tooltip>
  );
}

/* ---------- Explain block: simple vs technical ---------- */
export function Explain({ simple, technical }: { simple: ReactNode; technical: ReactNode }) {
  const { explain } = useStore();
  return (
    <div className="stack">
      <p className="page-lede" style={{ marginTop: 0 }}>{explain === "simple" ? simple : technical}</p>
      <details className="disclosure">
        <summary>
          <Icon name="chevronRight" size={14} />
          {explain === "simple" ? "Technical details" : "Simple explanation"}
        </summary>
        <div>{explain === "simple" ? technical : simple}</div>
      </details>
    </div>
  );
}

/* ---------- Page header ---------- */
export function PageHead({ eyebrow, title, lede, actions }: { eyebrow?: string; title: string; lede?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="page-head">
      <div style={{ minWidth: 0, flex: "1 1 420px" }}>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1 className="page-title">{title}</h1>
        {lede && <div style={{ marginTop: 8 }}>{lede}</div>}
      </div>
      {actions && <div className="row">{actions}</div>}
    </header>
  );
}

/* ---------- Tabs ---------- */
export function Tabs<T extends string>({ tabs, value, onChange, label }: { tabs: { id: T; label: ReactNode; disabled?: boolean }[]; value: T; onChange: (v: T) => void; label: string }) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const onKey = (e: KeyboardEvent, i: number) => {
    const dir = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!dir) return;
    e.preventDefault();
    let j = i;
    for (let n = 0; n < tabs.length; n++) {
      j = (j + dir + tabs.length) % tabs.length;
      if (!tabs[j].disabled) break;
    }
    onChange(tabs[j].id);
    refs.current[j]?.focus();
  };
  return (
    <div className="tabs" role="tablist" aria-label={label}>
      {tabs.map((t, i) => (
        <button
          key={t.id}
          ref={(el) => {
            refs.current[i] = el;
          }}
          role="tab"
          className="tab"
          aria-selected={t.id === value}
          tabIndex={t.id === value ? 0 : -1}
          disabled={t.disabled}
          onClick={() => onChange(t.id)}
          onKeyDown={(e) => onKey(e, i)}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

/* ---------- Segmented control ---------- */
export function Segmented<T extends string>({ options, value, onChange, label }: { options: { id: T; label: ReactNode; disabled?: boolean }[]; value: T; onChange: (v: T) => void; label: string }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.id} type="button" aria-pressed={o.id === value} disabled={o.disabled} onClick={() => onChange(o.id)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

/* ---------- Slider / toggle / select ---------- */
export function Slider({ label, value, min, max, step, onChange, format, disabled, hint }: { label: ReactNode; value: number; min: number; max: number; step: number; onChange: (v: number) => void; format?: (v: number) => string; disabled?: boolean; hint?: ReactNode }) {
  const id = useId();
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        <span>{label}</span>
        <output className="num" htmlFor={id}>
          {format ? format(value) : value}
        </output>
      </label>
      <input id={id} type="range" min={min} max={max} step={step} value={value} disabled={disabled} onChange={(e) => onChange(Number(e.target.value))} />
      {hint && <div className="faint" style={{ fontSize: 12 }}>{hint}</div>}
    </div>
  );
}

export function Toggle({ label, checked, onChange, disabled }: { label: ReactNode; checked: boolean; onChange: (v: boolean) => void; disabled?: boolean }) {
  return (
    <label className="toggle">
      <input type="checkbox" role="switch" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

export function Select<T extends string>({ label, value, options, onChange, disabled }: { label: ReactNode; value: T; options: { id: T; label: string; disabled?: boolean }[]; onChange: (v: T) => void; disabled?: boolean }) {
  const id = useId();
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <select id={id} className="select" value={value} disabled={disabled} onChange={(e) => onChange(e.target.value as T)}>
        {options.map((o) => (
          <option key={o.id} value={o.id} disabled={o.disabled}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

/* ---------- Progress / skeleton ---------- */
export function Progress({ value, label }: { value: number; label: string }) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div className="progress" role="progressbar" aria-label={label} aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <span style={{ width: `${pct}%` }} />
    </div>
  );
}

export function Skeleton({ h = 16, w = "100%", style }: { h?: number | string; w?: number | string; style?: CSSProperties }) {
  return <div className="skeleton" style={{ height: h, width: w, ...style }} aria-hidden="true" />;
}

/* ---------- Empty & error states ---------- */
export function Empty({ icon = "image", title, children, action }: { icon?: IconName; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Icon name={icon} size={22} />
      </div>
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action}
    </div>
  );
}

export function ErrorState({ error, onRetry }: { error: ApiError | { body: { title: string; detail: string; hint?: string; retryable?: boolean } }; onRetry?: () => void }) {
  const b = error.body;
  return (
    <div className="callout callout-error" role="alert">
      <Icon name="alert" size={16} style={{ color: "var(--error)" }} />
      <div className="stack" style={{ gap: 4 }}>
        <strong>{b.title}</strong>
        <span>{b.detail}</span>
        {b.hint && <span className="muted">How to fix: {b.hint}</span>}
        {onRetry && b.retryable !== false && (
          <div>
            <Button size="sm" icon="reset" onClick={onRetry}>
              Retry
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}

export function Callout({ tone = "info", icon, children, title }: { tone?: "info" | "warning" | "error" | "plain"; icon?: IconName; title?: ReactNode; children: ReactNode }) {
  const ic = icon ?? (tone === "warning" ? "alert" : tone === "error" ? "alert" : "info");
  const color = tone === "warning" ? "var(--warning)" : tone === "error" ? "var(--error)" : "var(--accent-2)";
  return (
    <div className={`callout ${tone !== "plain" ? "callout-" + tone : ""}`} role={tone === "error" ? "alert" : undefined}>
      <Icon name={ic} size={16} style={{ color }} />
      <div>
        {title && <strong style={{ display: "block", marginBottom: 2 }}>{title}</strong>}
        {children}
      </div>
    </div>
  );
}

/* ---------- Dialog ---------- */
export function Dialog({ open, onClose, title, children, footer }: { open: boolean; onClose: () => void; title: string; children: ReactNode; footer?: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const prev = document.activeElement as HTMLElement | null;
    ref.current?.focus();
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      prev?.focus();
    };
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="dialog-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="dialog" role="dialog" aria-modal="true" aria-label={title} tabIndex={-1} ref={ref}>
        <div className="row between" style={{ marginBottom: 12 }}>
          <h2 style={{ fontSize: "var(--text-xl)" }}>{title}</h2>
          <Button variant="ghost" iconOnly icon="x" label="Close" onClick={onClose} />
        </div>
        {children}
        {footer && <div className="row" style={{ justifyContent: "flex-end", marginTop: 16 }}>{footer}</div>}
      </div>
    </div>
  );
}

/* ---------- Toasts ---------- */
export function Toasts() {
  const { toasts, dismiss } = useStore();
  return (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className="toast">
          <Icon
            name={t.kind === "success" ? "check" : t.kind === "error" ? "alert" : "info"}
            size={16}
            style={{ color: t.kind === "success" ? "var(--success)" : t.kind === "error" ? "var(--error)" : "var(--accent-2)", marginTop: 2 }}
          />
          <div style={{ flex: 1 }}>
            <strong>{t.title}</strong>
            {t.body && <span className="muted">{t.body}</span>}
          </div>
          <Button variant="ghost" size="sm" iconOnly icon="x" label="Dismiss notification" onClick={() => dismiss(t.id)} />
        </div>
      ))}
    </div>
  );
}

/* ---------- Key/value list ---------- */
export function KV({ items }: { items: [ReactNode, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([k, v], i) => (
        <div key={i} style={{ display: "contents" }}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/* ---------- Data table with sortable columns ---------- */
export interface Column<T> {
  key: string;
  label: ReactNode;
  render: (row: T) => ReactNode;
  sort?: (row: T) => number | string | null;
  align?: "right";
}
export function DataTable<T>({ rows, columns, caption, initialSort, maxRows }: { rows: T[]; columns: Column<T>[]; caption: string; initialSort?: { key: string; dir: 1 | -1 }; maxRows?: number }) {
  const [sort, setSort] = useState(initialSort ?? null);
  const col = columns.find((c) => c.key === sort?.key);
  const sorted = col?.sort
    ? [...rows].sort((a, b) => {
        const x = col.sort!(a);
        const y = col.sort!(b);
        if (x === null) return 1;
        if (y === null) return -1;
        return (x < y ? -1 : x > y ? 1 : 0) * (sort!.dir ?? 1);
      })
    : rows;
  const shown = maxRows ? sorted.slice(0, maxRows) : sorted;
  return (
    <div className="table-wrap">
      <table className="table">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key} className={c.align === "right" ? "r" : ""} aria-sort={sort?.key === c.key ? (sort.dir === 1 ? "ascending" : "descending") : undefined}>
                {c.sort ? (
                  <button onClick={() => setSort((s) => ({ key: c.key, dir: s?.key === c.key ? ((-s.dir) as 1 | -1) : -1 }))}>
                    {c.label}
                    {sort?.key === c.key && <Icon name="chevronDown" size={12} style={{ transform: sort.dir === 1 ? "rotate(180deg)" : undefined }} />}
                  </button>
                ) : (
                  c.label
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {shown.map((r, i) => (
            <tr key={i}>
              {columns.map((c) => (
                <td key={c.key} className={c.align === "right" ? "r num" : ""}>
                  {c.render(r)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ---------- Before/after comparison slider ---------- */
export function CompareSlider({ before, after, beforeLabel, afterLabel, alt }: { before: string; after: string; beforeLabel: string; afterLabel: string; alt: string }) {
  const [pos, setPos] = useState(50);
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef(false);
  const move = (clientX: number) => {
    const r = ref.current?.getBoundingClientRect();
    if (!r) return;
    setPos(Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100)));
  };
  return (
    <div
      className="compare"
      ref={ref}
      onPointerDown={(e) => {
        drag.current = true;
        (e.target as Element).setPointerCapture?.(e.pointerId);
        move(e.clientX);
      }}
      onPointerMove={(e) => drag.current && move(e.clientX)}
      onPointerUp={() => (drag.current = false)}
    >
      <img src={after} alt={`${alt}: ${afterLabel}`} draggable={false} />
      <div className="compare-top" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>
        <img src={before} alt={`${alt}: ${beforeLabel}`} draggable={false} />
      </div>
      <span className="compare-label" style={{ left: 8 }}>
        {beforeLabel}
      </span>
      <span className="compare-label" style={{ right: 8 }}>
        {afterLabel}
      </span>
      <div className="compare-handle" style={{ left: `${pos}%` }}>
        <button
          type="button"
          role="slider"
          aria-label="Comparison position"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(pos)}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") setPos((p) => Math.max(0, p - 5));
            if (e.key === "ArrowRight") setPos((p) => Math.min(100, p + 5));
          }}
        >
          <Icon name="chevronLeft" size={12} />
        </button>
      </div>
    </div>
  );
}

/* ---------- Requires an analysis ---------- */
export function NeedsAnalysis({ what }: { what: string }) {
  const { slide } = useStore();
  return (
    <Card>
      <Empty
        icon="flask"
        title={slide ? "Run an analysis first" : "No slide selected"}
        action={
          <a className="btn btn-primary" href="#/new">
            <Icon name="plus" size={16} /> {slide ? "Start analysis" : "Choose a slide"}
          </a>
        }
      >
        {slide
          ? `${what} appears after the pipeline has processed ${slide.name}.`
          : `${what} needs a slide. Pick the bundled sample (1.8 MB) or upload your own.`}
      </Empty>
    </Card>
  );
}
