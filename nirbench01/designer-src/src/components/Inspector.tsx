/** Settings of the selected block, or an overview of the model. */
import { useMemo } from "react";
import { ArrowDownUp, Copy, Trash2 } from "lucide-react";
import { analyse } from "../lib/dag-parser";
import { labelOf, layerDefinitions, showShape, type ParamDef, type ParamValue } from "../lib/layer-definitions";
import { useFlowStore, type BlockNode } from "../lib/flow-store";
import { branches, MULTI_SCALE } from "../lib/multi-scale";
import { convolutionSizes, fieldSize, receptiveFields, wholeSpan, type Fields } from "../lib/receptive-field";
import { siteDatasets } from "../lib/site";
import { SpectrumPlot, type Band } from "./SpectrumPlot";

/** The receptive fields to draw for one block: one, or one per branch. */
function bandsOf(node: BlockNode, { fields, shapes }: Fields): Band[] {
  const field = fields.get(node.id), { type, params } = node.data;
  if (!field || type === "Input") return [];
  if (type === MULTI_SCALE)
    return branches(params).widths.map((k) => ({ label: `Kernel ${k}: `, field: fields.get(`${node.id}/k${k}`)!, vector: false }));
  return [{ label: "", field, vector: shapes.get(node.id)!.length === 1 }];
}
const sizeOf = (b: Band) => { const s = wholeSpan(b.field); return b.vector ? s.hi - s.lo + 1 : fieldSize(b.field); };
const inChannels = (sizes: number[]) => `${sizes.join(", ")} ${sizes.length === 1 && sizes[0] === 1 ? "channel" : "channels"}`;

function Field({ def, value, id, onChange }: { def: ParamDef; value: ParamValue; id: string; onChange: (v: ParamValue) => void }) {
  if (def.type === "boolean")
    return <label className="field check"><input type="checkbox" checked={value === true} onChange={(e) => onChange(e.target.checked)} />{def.label}</label>;
  return (
    <div className="field">
      <label htmlFor={id}>{def.label}</label>
      {def.type === "select" ? (
        <select id={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>{def.options!.map((o) => <option key={o}>{o}</option>)}</select>
      ) : (
        <input id={id} type={def.type === "number" ? "number" : "text"} value={String(value)} min={def.min} max={def.max} step={def.integer ? 1 : "any"}
          placeholder={def.optional ? "auto" : undefined} aria-describedby={def.help ? `${id}-help` : undefined}
          onChange={(e) => onChange(def.type === "number" && e.target.value !== "" ? Number(e.target.value) : e.target.value)} />
      )}
      {def.help && <small id={`${id}-help`}>{def.help}</small>}
    </div>
  );
}

function BlockSettings({ node, fields }: { node: BlockNode; fields: Fields }) {
  const { analysis, nodes, setParam, rename, swapInputs, remove, copy, paste } = useFlowStore();
  const { type, name, params } = node.data;
  const def = layerDefinitions[type];
  const shape = analysis.shapes.get(node.id), weights = analysis.weights.get(node.id), error = analysis.errors.get(node.id);
  const inputs = analysis.blocks.find((b) => b.id === node.id)?.inputs ?? [];
  const nameOf = (id: string) => nodes.find((x) => x.id === id)?.data.name ?? id;
  const bands = bandsOf(node, fields);
  const fixed = type === "Input" || type === "Output";
  return (
    <div className="inspector">
      <h2>{labelOf(type)}</h2>
      <p className="muted">{def.description}</p>
      {error && <p className="notice" role="status">{error}</p>}
      <dl className="facts">
        <div><dt>Output shape</dt><dd>{shape ? showShape(shape) : "—"}</dd></div>
        <div><dt>Parameters</dt><dd>{weights ? (weights.trainable + weights.frozen).toLocaleString("en-GB") : "—"}</dd></div>
        {!!bands.length && <div><dt>Receptive field</dt><dd>{inChannels(bands.map(sizeOf))}</dd></div>}
      </dl>
      {type !== "Input" && <SpectrumPlot bands={bands} marked={fields.blocks.some((b) => b.type === "MarkLayer")} />}
      <div className="field"><label htmlFor="block-name">Layer name</label>
        <input id="block-name" type="text" value={name} spellCheck={false} onChange={(e) => rename(node.id, e.target.value)} /></div>
      {def.params.map((d) => <Field key={d.key} def={d} id={`p-${d.key}`} value={params[d.key] ?? ""} onChange={(v) => setParam(node.id, d.key, v)} />)}
      {inputs.length > 1 && (
        <div className="field"><span className="field-title">Inputs, in order</span>
          <ol className="inputs">{inputs.map((id) => <li key={id}>{nameOf(id)}</li>)}</ol>
          <button type="button" className="tool" onClick={() => swapInputs(node.id)}><ArrowDownUp size={14} />Reverse order</button></div>
      )}
      <div className="inspector-actions">
        {!fixed && <button type="button" className="tool" onClick={() => { copy(); paste(); }}><Copy size={14} />Duplicate</button>}
        <button type="button" className="tool danger" onClick={() => remove([node.id])}><Trash2 size={14} />Remove</button>
      </div>
    </div>
  );
}

function Overview({ fields }: { fields: Fields }) {
  const { analysis, nodes, edges, length, select } = useFlowStore();
  const number = (x: number) => x.toLocaleString("en-GB");
  const fits = new Map<number, boolean>();
  for (const d of siteDatasets) if (!fits.has(d.features)) fits.set(d.features, analysis.ok && analyse(nodes, edges, d.features).ok);
  const failing = siteDatasets.filter((d) => !fits.get(d.features));
  const sizes = convolutionSizes(fields);
  return (
    <div className="inspector">
      <h2>Model overview</h2>
      <p className="muted">Select a block to change its settings.</p>
      <dl className="facts">
        <div><dt>Blocks</dt><dd>{number(nodes.length)}</dd></div>
        <div><dt>Input channels</dt><dd>{number(length)}</dd></div>
        <div><dt>Trainable parameters</dt><dd>{analysis.ok ? number(analysis.total.trainable) : "—"}</dd></div>
        <div><dt>Non-trainable parameters</dt><dd>{analysis.ok ? number(analysis.total.frozen) : "—"}</dd></div>
        {!!sizes.length && <div><dt>Convolutional receptive fields</dt><dd>{sizes.length > 4 ? `${sizes[0]} to ${sizes[sizes.length - 1]} channels` : inChannels(sizes)}</dd></div>}
        {!!siteDatasets.length && <div><dt>Benchmark compatibility</dt><dd>{analysis.ok ? `${siteDatasets.length - failing.length}/${siteDatasets.length} datasets` : "—"}</dd></div>}
      </dl>
      <SpectrumPlot bands={[]} marked={false} />
      {analysis.ok && !!failing.length && (
        <p className="notice">Some layers need more channels than these datasets have: {[...new Set(failing.map((d) => d.features))].sort((a, b) => a - b).join(", ")} channels.</p>
      )}
      {!analysis.ok && (
        <div className="todo"><h3>To finish the model</h3><ul>
          {analysis.problems.map((p) => <li key={p}>{p}</li>)}
          {[...analysis.errors].map(([id, message]) => <li key={id}><button type="button" onClick={() => select(id)}>{nodes.find((x) => x.id === id)?.data.name}</button>: {message}</li>)}
        </ul></div>
      )}
    </div>
  );
}

export function Inspector() {
  const chosen = useFlowStore((s) => s.nodes).filter((x) => x.selected);
  const analysis = useFlowStore((s) => s.analysis);
  const fields = useMemo(() => receptiveFields(analysis.blocks, analysis.shapes), [analysis]);
  return chosen.length === 1 ? <BlockSettings key={chosen[0].id} node={chosen[0]} fields={fields} /> : <Overview fields={fields} />;
}
