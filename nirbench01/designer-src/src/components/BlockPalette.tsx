/** Layers to drag, and models to open. Adapted from BlockDL's BlockPalette.tsx (MPL-2.0). */
import { useState } from "react";
import { CATEGORY_ORDER, labelOf, layerDefinitions } from "../lib/layer-definitions";
import { useFlowStore } from "../lib/flow-store";
import { siteModels, type SiteModel } from "../lib/site";

export function BlockPalette({ onOpenModel, busy }: { onOpenModel: (m: SiteModel) => void; busy: string }) {
  const [tab, setTab] = useState<"layers" | "models">("layers");
  const [query, setQuery] = useState("");
  const addBlock = useFlowStore((s) => s.addBlock);
  const q = query.trim().toLowerCase();
  const match = (...texts: string[]) => texts.join(" ").toLowerCase().includes(q);
  const models = siteModels.filter((m) => match(m.name, m.family, m.subtitle));
  const groups = CATEGORY_ORDER.map((category) => ({
    category,
    types: Object.keys(layerDefinitions).filter((t) => layerDefinitions[t].category === category && match(t, labelOf(t), layerDefinitions[t].description, category)),
  })).filter((g) => g.types.length);

  return (
    <aside className="palette" aria-label="Layers and models">
      <div className="panel-tabs" role="tablist" aria-label="Palette">
        <button type="button" role="tab" aria-selected={tab === "layers"} onClick={() => setTab("layers")}>Layers</button>
        <button type="button" role="tab" aria-selected={tab === "models"} onClick={() => setTab("models")}>Benchmark models</button>
      </div>
      <input type="search" className="palette-search" aria-label={`Search ${tab}`} placeholder={tab === "layers" ? "Search layers…" : "Search models…"} value={query} onChange={(e) => setQuery(e.target.value)} />
      <div className="palette-list">
        {tab === "layers" ? (
          <>
            <p className="palette-hint">Drag a layer onto the canvas, or click it to add it after the selected block.</p>
            {groups.map((g) => (
              <section key={g.category} data-category={g.category}>
                <h3>{g.category}</h3>
                {g.types.map((t) => (
                  <button type="button" key={t} className="palette-item" draggable onClick={() => addBlock(t)}
                    onDragStart={(e) => { e.dataTransfer.setData("application/x-nirbench-layer", t); e.dataTransfer.effectAllowed = "copy"; }}>
                    <b>{labelOf(t)}</b><small>{layerDefinitions[t].description}</small>
                  </button>
                ))}
              </section>
            ))}
            {!groups.length && <p className="palette-hint">No layer matches this search.</p>}
          </>
        ) : (
          <>
            <p className="palette-hint">Opening a model replaces the canvas. Undo brings your design back.</p>
            {models.map((m) => (
              <button type="button" key={m.id} className="palette-item model" disabled={!!busy} onClick={() => onOpenModel(m)}>
                <b>{m.name}</b><small>{busy === m.id ? "Opening…" : m.subtitle}</small>
              </button>
            ))}
            {!models.length && <p className="palette-hint">{siteModels.length ? "No model matches this search." : "The model list (data.js) could not be read."}</p>}
          </>
        )}
      </div>
    </aside>
  );
}
