/**
 * Graph analysis: order the blocks, then work out shapes, weights and problems.
 * Adapted from BlockDL's dag-parser.ts and shape-computation.ts (MPL-2.0).
 */
import {
  inputCountError, layerDefinitions, paramError,
  type Params, type Shape, type Weights,
} from "./layer-definitions";
import { layerNames } from "./multi-scale";

export interface GraphNode { id: string; data: { type: string; name: string; params: Params } }
export interface GraphEdge { source: string; target: string }

export interface Block {
  id: string; type: string; name: string; params: Params;
  /** Source block ids, in connection order. */
  inputs: string[];
}
export interface Analysis {
  blocks: Block[];
  shapes: Map<string, Shape>;
  weights: Map<string, Weights>;
  errors: Map<string, string>;
  /** Problems that belong to the whole model. */
  problems: string[];
  total: Weights;
  ok: boolean;
}

/** Stable topological order. Returns null when there is a cycle. */
export function orderBlocks(nodes: GraphNode[], edges: GraphEdge[]): Block[] | null {
  const inputs = new Map<string, string[]>(nodes.map((n) => [n.id, []]));
  for (const e of edges) if (inputs.has(e.source)) inputs.get(e.target)?.push(e.source);
  const placed = new Set<string>();
  const out: Block[] = [];
  let waiting = nodes;
  while (waiting.length) {
    const next = waiting.filter((n) => {
      if (!inputs.get(n.id)!.every((id) => placed.has(id))) return true;
      placed.add(n.id);
      out.push({ id: n.id, ...n.data, inputs: inputs.get(n.id)! });
      return false;
    });
    if (next.length === waiting.length) return null;
    waiting = next;
  }
  return out;
}

export function analyse(nodes: GraphNode[], edges: GraphEdge[], length: number): Analysis {
  const result: Analysis = {
    blocks: [], shapes: new Map(), weights: new Map(), errors: new Map(),
    problems: [], total: { trainable: 0, frozen: 0 }, ok: false,
  };
  const { shapes, weights, errors, problems, total } = result;
  const count = (type: string) => nodes.filter((n) => n.data.type === type).length;
  for (const [type, label] of [["Input", "Spectrum"], ["Output", "Prediction"]]) {
    if (count(type) !== 1) problems.push(count(type) ? `Keep only one ${label} block.` : `Add a ${label} block.`);
  }
  const blocks = orderBlocks(nodes, edges);
  if (!blocks) {
    problems.push("The connections form a loop. Remove one of them.");
    return result;
  }
  result.blocks = blocks;

  const names = new Map<string, number>();
  for (const b of blocks) for (const name of layerNames(b)) names.set(name, (names.get(name) ?? 0) + 1);
  const used = new Set(edges.map((e) => e.source));

  for (const b of blocks) {
    const def = layerDefinitions[b.type];
    const fail = (message: string) => errors.set(b.id, message);
    if (!/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(b.name)) fail("Use letters, digits, _, - or . in the layer name.");
    else {
      const twice = layerNames(b).find((name) => names.get(name)! > 1);
      if (twice) fail(`Another layer is also named "${twice}".`);
    }
    const bad = paramError(b.type, b.params) ?? inputCountError(b.type, b.inputs.length);
    if (bad) { fail(bad); continue; }
    if (b.type === "Input") { shapes.set(b.id, [length, 1]); weights.set(b.id, { trainable: 0, frozen: 0 }); }
    else {
      const incoming = b.inputs.map((id) => shapes.get(id));
      if (incoming.some((s) => !s)) continue; // the first broken block carries the message
      try {
        shapes.set(b.id, def.shape(incoming as Shape[], b.params));
        const c = def.weights?.(incoming as Shape[], b.params) ?? { trainable: 0, frozen: 0 };
        weights.set(b.id, c);
        total.trainable += c.trainable;
        total.frozen += c.frozen;
      } catch (error) { fail((error as Error).message); continue; }
    }
    if (b.type !== "Output" && !used.has(b.id) && !errors.has(b.id)) fail("The output of this block is not connected.");
  }
  result.ok = !problems.length && !errors.size;
  return result;
}
