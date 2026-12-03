// Virtualized patch gallery: only rows on screen are rendered, so thousands of patches stay smooth.
import { useVirtualizer } from "@tanstack/react-virtual";
import { useEffect, useRef, useState } from "react";
import { urls, type Tile } from "../lib/api";

export function PatchGallery({
  aid,
  items,
  selected,
  onSelect,
  tag,
  height = 460,
}: {
  aid: string;
  items: { tile: Tile; index: number }[];
  selected: number | null;
  onSelect: (index: number) => void;
  tag?: (t: Tile) => string;
  height?: number;
}) {
  const parent = useRef<HTMLDivElement>(null);
  const [cols, setCols] = useState(5);
  useEffect(() => {
    const el = parent.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setCols(Math.max(2, Math.floor((el.clientWidth - 8) / 122))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const rows = Math.ceil(items.length / cols);
  const cell = parent.current ? (parent.current.clientWidth - 8 - (cols - 1) * 10) / cols : 112;
  const v = useVirtualizer({ count: rows, getScrollElement: () => parent.current, estimateSize: () => cell + 10, overscan: 3 });
  useEffect(() => v.measure(), [cell, cols]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!items.length) return <p className="faint">No patches match this filter.</p>;
  return (
    <div ref={parent} style={{ height: Math.min(height, rows * (cell + 10) + 4), overflowY: "auto", paddingRight: 8 }} role="listbox" aria-label={`Patch gallery, ${items.length} patches`}>
      <div style={{ height: v.getTotalSize(), position: "relative" }}>
        {v.getVirtualItems().map((row) => (
          <div key={row.key} className="patch-grid" style={{ position: "absolute", top: row.start, left: 0, right: 0, gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
            {items.slice(row.index * cols, row.index * cols + cols).map(({ tile, index }) => (
              <button
                key={index}
                type="button"
                role="option"
                className="patch"
                aria-selected={selected === index}
                aria-pressed={selected === index}
                aria-label={`Patch at ${tile.x}, ${tile.y}${tile.passed ? "" : ", rejected"}`}
                onClick={() => onSelect(index)}
                style={{ height: cell }}
              >
                <img src={urls.patch(aid, index)} alt="" loading="lazy" />
                {tag && <span className="patch-tag">{tag(tile)}</span>}
              </button>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
