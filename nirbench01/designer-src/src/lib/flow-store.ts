/**
 * Editor state: blocks, connections, history and the live analysis.
 * Adapted from BlockDL's flow-store.ts (MPL-2.0).
 */
import { create } from "zustand";
import { applyEdgeChanges, applyNodeChanges, type Connection, type Edge, type EdgeChange, type Node, type NodeChange } from "@xyflow/react";
import { analyse, type Analysis } from "./dag-parser";
import { defaultParams, layerDefinitions, type ParamValue, type Params } from "./layer-definitions";
import { arrange, NODE_HEIGHT } from "./layout";
import { importPython, snake } from "./python-import";

export type BlockNode = Node<{ type: string; name: string; params: Params }, "layerNode">;
interface Snapshot { nodes: BlockNode[]; edges: Edge[]; modelName: string }
interface FlowState extends Snapshot {
  length: number;
  /** The dataset picked for its length. Empty when the length was typed: several datasets can share one. */
  dataset: string;
  analysis: Analysis;
  past: Snapshot[];
  future: Snapshot[];
  notes: string[];
  error: string;
  /** Changes whenever the canvas should show the whole model again. */
  fitKey: number;
  clipboard: { nodes: BlockNode[]; edges: Edge[] };
  onNodesChange: (changes: NodeChange<BlockNode>[]) => void;
  onEdgesChange: (changes: EdgeChange[]) => void;
  checkpoint: (group?: string) => void;
  connect: (c: Connection) => void;
  canConnect: (c: { source: string | null; target: string | null }) => boolean;
  addBlock: (type: string, position?: { x: number; y: number }) => void;
  setParam: (id: string, key: string, value: ParamValue) => void;
  rename: (id: string, name: string) => void;
  swapInputs: (id: string) => void;
  remove: (ids: string[]) => void;
  removeSelected: () => void;
  copy: () => void;
  paste: () => void;
  select: (id: string | null) => void;
  setModelName: (name: string) => void;
  setLength: (length: number, dataset?: string) => void;
  tidy: () => void;
  blank: () => void;
  open: (source: string, name?: string) => boolean;
  dismiss: () => void;
  setError: (message: string) => void;
  undo: () => void;
  redo: () => void;
}

const HISTORY = 60;
const DRAFT = "nirbench-designer-draft";
let serial = 0;
const newId = () => `b${Date.now().toString(36)}${(serial++).toString(36)}`;
const edge = (source: string, target: string): Edge => ({ id: `${source}>${target}`, source, target, type: "smoothstep" });
const block = (type: string, name: string, x = 0, y = 0): BlockNode =>
  ({ id: newId(), type: "layerNode", position: { x, y }, data: { type, name, params: defaultParams(type) } });

function freeName(type: string, nodes: BlockNode[], wanted?: string): string {
  const names = new Set(nodes.map((n) => n.data.name));
  if (wanted && !names.has(wanted)) return wanted;
  const base = (wanted ?? (type === "Input" ? "spectrum" : type === "Output" ? "prediction" : snake(type))).replace(/_\d+$/, "");
  if (!names.has(base) && (type === "Input" || type === "Output")) return base;
  let i = 1;
  while (names.has(`${base}_${i}`)) i++;
  return `${base}_${i}`;
}

function starter(): Snapshot {
  const nodes = [block("Input", "spectrum"), block("Conv1D", "conv1d_1"), block("GlobalAveragePooling1D", "gap"), block("Output", "prediction")];
  nodes[1].data.params.activation = "relu";
  const edges = nodes.slice(1).map((n, i) => edge(nodes[i].id, n.id));
  return { nodes: arrange(nodes, edges), edges, modelName: "MyModel" };
}

function readDraft(): (Snapshot & { length: number; dataset?: string }) | null {
  try {
    const d = JSON.parse(localStorage.getItem(DRAFT) ?? "null");
    if (!d?.nodes?.length || d.nodes.some((n: BlockNode) => !layerDefinitions[n.data.type])) return null;
    return d;
  } catch { return null; }
}

const first = readDraft() ?? { ...starter(), length: 700, dataset: "" };
let lastGroup = "", lastTime = 0;

export const useFlowStore = create<FlowState>((set, get) => {
  /** Apply a change to the model and refresh what depends on it. */
  const update = (change: Partial<Snapshot & { length: number }>, more: Partial<FlowState> = {}) => {
    const { nodes, edges, length } = { ...get(), ...change };
    set({ ...change, ...more, analysis: analyse(nodes, edges, length) });
  };
  const snapshot = (): Snapshot => { const { nodes, edges, modelName } = get(); return { nodes, edges, modelName }; };

  return {
    ...first,
    dataset: first.dataset ?? "",
    analysis: analyse(first.nodes, first.edges, first.length),
    past: [], future: [], notes: [], error: "", fitKey: 0, clipboard: { nodes: [], edges: [] },

    checkpoint: (group = "") => {
      const now = Date.now();
      const merge = group && group === lastGroup && now - lastTime < 1200;
      lastGroup = group; lastTime = now;
      if (!merge) set({ past: [...get().past, snapshot()].slice(-HISTORY), future: [] });
    },
    onNodesChange: (changes) => set({ nodes: applyNodeChanges(changes.filter((c) => c.type !== "remove"), get().nodes) }),
    onEdgesChange: (changes) => {
      const removed = changes.some((c) => c.type === "remove");
      if (removed) get().checkpoint();
      update({ edges: applyEdgeChanges(changes, get().edges) });
    },

    canConnect: ({ source, target }) => {
      if (!source || !target || source === target) return false;
      const { edges, nodes } = get();
      if (edges.some((e) => e.source === source && e.target === target)) return false;
      if (nodes.find((x) => x.id === target)?.data.type === "Input") return false;
      const seen = new Set<string>(), todo = [target];
      while (todo.length) {
        const id = todo.pop()!;
        if (id === source) return false; // would close a loop
        if (!seen.has(id)) { seen.add(id); edges.forEach((e) => e.source === id && todo.push(e.target)); }
      }
      return true;
    },
    connect: (c) => {
      if (!get().canConnect(c)) return;
      get().checkpoint();
      const { edges, nodes } = get();
      const single = layerDefinitions[nodes.find((x) => x.id === c.target)!.data.type].inputs === "one";
      update({ edges: [...edges.filter((e) => !(single && e.target === c.target)), edge(c.source, c.target)] });
    },

    addBlock: (type, position) => {
      get().checkpoint();
      let { nodes, edges } = get();
      const added = block(type, freeName(type, nodes), position?.x, position?.y);
      if (!position) {
        // Clicked in the palette: place it after the selected block, or before the prediction.
        const output = nodes.find((x) => x.data.type === "Output");
        const chosen = nodes.find((x) => x.selected) ?? nodes.find((x) => x.id === edges.find((e) => e.target === output?.id)?.source);
        const after = chosen?.data.type === "Output" ? nodes.find((x) => x.id === edges.find((e) => e.target === chosen.id)?.source) : chosen;
        const gap = NODE_HEIGHT + 38;
        if (after && type !== "Input") {
          const y = after.position.y + gap;
          added.position = { x: after.position.x, y };
          const out = edges.filter((e) => e.source === after.id);
          if (type !== "Output" && out.length === 1) {
            edges = edges.map((e) => (e === out[0] ? edge(added.id, e.target) : e));
            nodes = nodes.map((x) => (x.position.y >= y - 10 ? { ...x, position: { ...x.position, y: x.position.y + gap } } : x));
          } else if (out.length) added.position.x += 230;
          edges = [...edges, edge(after.id, added.id)];
        } else added.position = { x: 0, y: Math.max(-gap, ...nodes.map((x) => x.position.y)) + gap };
      }
      update({ nodes: [...nodes.map((x) => ({ ...x, selected: false })), { ...added, selected: true }], edges });
    },
    setParam: (id, key, value) => {
      get().checkpoint(`${id}.${key}`);
      update({ nodes: get().nodes.map((x) => (x.id === id ? { ...x, data: { ...x.data, params: { ...x.data.params, [key]: value } } } : x)) });
    },
    rename: (id, name) => {
      get().checkpoint(`${id}.name`);
      update({ nodes: get().nodes.map((x) => (x.id === id ? { ...x, data: { ...x.data, name } } : x)) });
    },
    swapInputs: (id) => {
      get().checkpoint();
      const { edges } = get();
      update({ edges: [...edges.filter((e) => e.target !== id), ...edges.filter((e) => e.target === id).reverse()] });
    },
    remove: (ids) => {
      if (!ids.length) return;
      get().checkpoint();
      let { edges } = get();
      for (const id of ids) {
        const into = edges.filter((e) => e.target === id), out = edges.filter((e) => e.source === id);
        const rest = edges.filter((e) => e.source !== id && e.target !== id);
        // Close the gap when the block sat in a simple chain.
        const bridged = into.length === 1 ? out.map((e) => edge(into[0].source, e.target)).filter((e) => !rest.some((r) => r.id === e.id)) : [];
        edges = [...rest, ...bridged];
      }
      update({ nodes: get().nodes.filter((x) => !ids.includes(x.id)), edges });
    },
    removeSelected: () => {
      const { nodes, edges } = get();
      const ids = nodes.filter((x) => x.selected).map((x) => x.id);
      if (ids.length) get().remove(ids);
      else if (edges.some((e) => e.selected)) { get().checkpoint(); update({ edges: edges.filter((e) => !e.selected) }); }
    },
    copy: () => {
      const nodes = get().nodes.filter((x) => x.selected && x.data.type !== "Input" && x.data.type !== "Output");
      const ids = new Set(nodes.map((x) => x.id));
      if (nodes.length) set({ clipboard: { nodes, edges: get().edges.filter((e) => ids.has(e.source) && ids.has(e.target)) } });
    },
    paste: () => {
      const { clipboard, nodes, edges } = get();
      if (!clipboard.nodes.length) return;
      get().checkpoint();
      const ids = new Map<string, string>(), all = nodes.map((x) => ({ ...x, selected: false }));
      for (const x of clipboard.nodes) {
        const id = newId(); ids.set(x.id, id);
        all.push({ ...x, id, selected: true, position: { x: x.position.x + 230, y: x.position.y }, data: { ...x.data, params: { ...x.data.params }, name: freeName(x.data.type, all, x.data.name) } });
      }
      update({ nodes: all, edges: [...edges, ...clipboard.edges.map((e) => edge(ids.get(e.source)!, ids.get(e.target)!))] });
    },
    select: (id) => set({ nodes: get().nodes.map((x) => ({ ...x, selected: x.id === id })) }),

    setModelName: (modelName) => { get().checkpoint("model"); set({ modelName }); },
    setLength: (length, dataset = "") => update({ length }, { dataset }),
    tidy: () => { get().checkpoint(); set({ nodes: arrange(get().nodes, get().edges), fitKey: get().fitKey + 1 }); },
    blank: () => { get().checkpoint(); update(starter(), { notes: [], error: "", fitKey: get().fitKey + 1 }); },
    open: (source, name) => {
      try {
        // A valid length for reading; the current one may be mid-edit.
        const model = importPython(source, get().length);
        const ids = new Map(model.nodes.map((x) => [x.id, newId()]));
        const edges = model.edges.map((e) => edge(ids.get(e.source)!, ids.get(e.target)!));
        const nodes: BlockNode[] = model.nodes.map((x) => ({ id: ids.get(x.id)!, type: "layerNode", position: { x: 0, y: 0 }, data: x.data }));
        get().checkpoint();
        update({ nodes: arrange(nodes, edges), edges, modelName: name ?? model.name }, { notes: model.warnings, error: "", fitKey: get().fitKey + 1 });
        return true;
      } catch (e) { set({ error: (e as Error).message, notes: [] }); return false; }
    },
    dismiss: () => set({ notes: [], error: "" }),
    setError: (error) => set({ error, notes: [] }),
    undo: () => {
      const { past, future } = get();
      if (!past.length) return;
      lastGroup = "";
      update(past[past.length - 1], { past: past.slice(0, -1), future: [snapshot(), ...future], notes: [], error: "" });
    },
    redo: () => {
      const { past, future } = get();
      if (!future.length) return;
      lastGroup = "";
      update(future[0], { past: [...past, snapshot()], future: future.slice(1), notes: [], error: "" });
    },
  };
});

let timer = 0;
useFlowStore.subscribe((s, before) => {
  if (s.nodes === before.nodes && s.edges === before.edges && s.modelName === before.modelName && s.length === before.length && s.dataset === before.dataset) return;
  clearTimeout(timer);
  timer = window.setTimeout(() => {
    const nodes = s.nodes.map(({ id, type, position, data }) => ({ id, type, position, data }));
    try { localStorage.setItem(DRAFT, JSON.stringify({ nodes, edges: s.edges, modelName: s.modelName, length: s.length, dataset: s.dataset })); } catch { /* storage is off */ }
  }, 400);
});
