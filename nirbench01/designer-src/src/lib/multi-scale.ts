/**
 * The Multi-scale Conv1D block: parallel Conv1D layers with different kernel
 * widths on one input, then a merge. It is one block on the canvas only.
 * Everything downstream (code, receptive fields) sees standard Keras layers.
 */
import type { Block, GraphEdge, GraphNode } from "./dag-parser";
import { defaultParams, layerDefinitions, parseList, type Shape } from "./layer-definitions";

export const MULTI_SCALE = "MultiScaleConv1D";
const branchName = (name: string, width: number) => `${name}_k${width}`;

/** Names of the layers that a block becomes in Keras. */
export function layerNames(b: { type: string; name: string; params: Block["params"] }): string[] {
  if (b.type !== MULTI_SCALE) return [b.name];
  try { return [b.name, ...parseList(b.params.kernel_sizes, "Kernel widths").map((k) => branchName(b.name, k))]; } catch { return [b.name]; }
}

export function expand(blocks: Block[], shapes: Map<string, Shape>): { blocks: Block[]; shapes: Map<string, Shape> } {
  if (!blocks.some((b) => b.type === MULTI_SCALE)) return { blocks, shapes };
  const out: Block[] = [], all = new Map(shapes);
  for (const b of blocks) {
    if (b.type !== MULTI_SCALE || !shapes.has(b.id)) { out.push(b); continue; } // no shape: its settings are not valid yet
    const input = shapes.get(b.inputs[0])!;
    const { widths, filters } = branches(b.params);
    const ids = widths.map((kernel_size, i) => {
      const params = { ...defaultParams("Conv1D"), filters: filters[i], kernel_size, activation: b.params.activation, padding: b.params.padding };
      const id = `${b.id}/k${kernel_size}`;
      out.push({ id, type: "Conv1D", name: branchName(b.name, kernel_size), params, inputs: b.inputs });
      all.set(id, layerDefinitions.Conv1D.shape([input], params));
      return id;
    });
    const type = String(b.params.merge);
    out.push({ id: b.id, type, name: b.name, params: defaultParams(type), inputs: ids });
  }
  return { blocks: out, shapes: all };
}

export function branches(p: Block["params"]): { widths: number[]; filters: number[] } {
  const widths = parseList(p.kernel_sizes, "Kernel widths");
  let filters = parseList(p.filters, "Filters per branch");
  if (filters.length === 1) filters = widths.map(() => filters[0]);
  if (widths.length < 2) throw new Error("Give at least two kernel widths, such as 7, 15, 31.");
  if (new Set(widths).size < widths.length) throw new Error("Use each kernel width once.");
  if (filters.length !== widths.length) throw new Error(`Give one filter count, or one for each of the ${widths.length} kernel widths.`);
  if (p.merge !== "Concatenate" && new Set(filters).size > 1) throw new Error(`${p.merge} needs the same number of filters in every branch.`);
  return { widths, filters };
}

/** Turn the layers of a downloaded Multi-scale block back into one block. */
export function collapse(nodes: GraphNode[], edges: GraphEdge[]): { nodes: GraphNode[]; edges: GraphEdge[] } {
  const usual = defaultParams("Conv1D");
  for (const merge of nodes) {
    if (!layerDefinitions[MULTI_SCALE].params.find((d) => d.key === "merge")!.options!.includes(merge.data.type)) continue;
    if (merge.data.type === "Concatenate" && merge.data.params.axis !== -1) continue;
    const parts = edges.filter((e) => e.target === merge.id).map((e) => nodes.find((x) => x.id === e.source)!);
    const sources = new Set(parts.flatMap((x) => edges.filter((e) => e.target === x.id).map((e) => e.source)));
    const first = parts[0]?.data.params;
    if (parts.length < 2 || new Set(parts).size < parts.length || sources.size !== 1) continue;
    const fits = parts.every(({ id, data }) => data.type === "Conv1D" && data.name === branchName(merge.data.name, Number(data.params.kernel_size))
      && edges.filter((e) => e.source === id).length === 1 && data.params.padding !== "valid"
      && Object.keys(usual).every((k) => k === "filters" || k === "kernel_size" || data.params[k] === (k === "activation" || k === "padding" ? first[k] : usual[k])));
    if (!fits) continue;
    const gone = new Set(parts.map((x) => x.id)), list = (key: string) => parts.map((x) => x.data.params[key]).join(", ");
    const block: GraphNode = { ...merge, data: { type: MULTI_SCALE, name: merge.data.name, params: {
      kernel_sizes: list("kernel_size"), filters: list("filters"), activation: first.activation, padding: first.padding, merge: merge.data.type } } };
    nodes = nodes.filter((x) => !gone.has(x.id)).map((x) => (x === merge ? block : x));
    edges = [...edges.filter((e) => !gone.has(e.source) && !gone.has(e.target)), { source: [...sources][0], target: merge.id }];
  }
  return { nodes, edges };
}
