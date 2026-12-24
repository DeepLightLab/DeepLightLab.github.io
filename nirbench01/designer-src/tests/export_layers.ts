// One small model per palette layer and setting, for check_layers.py.
import { mkdirSync, writeFileSync } from "node:fs";
import { analyse, type GraphEdge, type GraphNode } from "../src/lib/dag-parser";
import { generateKerasCode } from "../src/lib/code-generation";
import { ACTIVATIONS, INITIALIZERS, defaultParams, layerDefinitions, type Params } from "../src/lib/layer-definitions";
import { importPython } from "../src/lib/python-import";

const out = process.argv[2], length = 101;
mkdirSync(out, { recursive: true });
const variants: Record<string, Params[]> = {
  Conv1D: [{ padding: "valid", strides: 3 }, { padding: "causal", dilation_rate: 4, use_bias: false }, { groups: 3, filters: 9, padding: "same", strides: 2 }, { l2: 0.001 },
    ...INITIALIZERS.map((kernel_initializer) => ({ kernel_initializer }))],
  MultiScaleConv1D: [{ padding: "causal", activation: "tanh" }, { merge: "Add" }, { merge: "Average", kernel_sizes: "3 5", filters: "4" }, { merge: "Maximum" }, { filters: "2, 5, 1" }],
  SeparableConv1D: [{ padding: "valid", strides: 2, depth_multiplier: 3 }, { use_bias: false, padding: "same", strides: 2 }],
  Conv1DTranspose: [{ padding: "valid", strides: 3, kernel_size: 2 }, { padding: "same", strides: 2 }, { padding: "valid", kernel_size: 7, strides: 2 }],
  MaxPooling1D: [{ pool_size: 3, strides: 2 }, { padding: "same", pool_size: 4 }], AveragePooling1D: [{ pool_size: 5 }, { padding: "same", pool_size: 3, strides: 1 }],
  Reshape: [{ target_shape: "3, -1" }, { target_shape: "-1" }], Concatenate: [{ axis: 1 }, { axis: 2 }], Activation: ACTIVATIONS.map((activation) => ({ activation })),
  LSTM: [{ return_sequences: true }, { bidirectional: true, dropout: 0.1 }, { bidirectional: true, return_sequences: true }],
  GRU: [{ return_sequences: true }, { bidirectional: true }], MultiHeadAttention: [{ value_dim: 5, output_shape: 7, dropout: 0.1 }],
  TransformerBlock: [{ num_heads: 3, mlp_ratio: 1.5, use_positional_encoding: false }], MarkLayer: [{ fraction: 0.29 }, { fraction: 1 }],
  _PatchEmbedding1D: [{ patch_num: 10, use_cls_token: false, pos_embedding: "learned" }], _TransformerEncoderBlock: [{ l2_reg: 0.01, dropout: 0.1 }],
  LeakyReLU: [{ negative_slope: 0.1 }], Dropout: [{ rate: 0 }], Cropping1D: [{ cropping: 4 }], ZeroPadding1D: [{ padding: 0 }],
};
const report: unknown[] = [];
for (const type of Object.keys(layerDefinitions)) {
  if (type === "Input" || type === "Output") continue;
  [{}, ...(variants[type] ?? [])].forEach((change, i) => {
    const nodes: GraphNode[] = [], edges: GraphEdge[] = [];
    const add = (id: string, t: string, params: Params, ...from: string[]) => { nodes.push({ id, data: { type: t, name: id, params: { ...defaultParams(t), ...params } } }); from.forEach((s) => edges.push({ source: s, target: id })); return id; };
    add("spectrum", "Input", {});
    const stem = add("stem", "Conv1D", { filters: 6, kernel_size: 3 }, "spectrum");
    const rule = layerDefinitions[type].inputs;
    const second = rule === "two" || rule === "many" ? [add("side", "Conv1D", { filters: 6, kernel_size: 1 }, "spectrum")] : [];
    add("tested", type, change, stem, ...second);
    add("flat", "Flatten", {}, "tested");
    add("prediction", "Output", {}, "flat");
    const a = analyse(nodes, edges, length);
    if (!a.ok) throw new Error(`${type} ${JSON.stringify(change)}: ${[...a.errors.values()]}`);
    const name = `L_${type}_${i}`, code = generateKerasCode(name, a.blocks, a.shapes);
    const back = importPython(code, length), b = analyse(back.nodes, back.edges, length);
    if (generateKerasCode(back.name, b.blocks, b.shapes) !== code) throw new Error(`${name}: reopened download differs`);
    writeFileSync(`${out}/${name}.py`, code);
    report.push({ name, change, total: a.total, shape: a.shapes.get("tested") });
  });
}
writeFileSync(`${out}/report.json`, JSON.stringify(report));
console.log(report.length, "layer models written");
