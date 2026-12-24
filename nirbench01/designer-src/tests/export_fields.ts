// Receptive fields of the site's models and of small test networks, for check_fields.py.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { analyse, type GraphEdge, type GraphNode } from "../src/lib/dag-parser";
import { generateKerasCode } from "../src/lib/code-generation";
import { defaultParams, type Params } from "../src/lib/layer-definitions";
import { importPython } from "../src/lib/python-import";
import { receptiveFields, type Field } from "../src/lib/receptive-field";

const [site, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const report: unknown[] = [];
function add(name: string, nodes: GraphNode[], edges: GraphEdge[], length: number) {
  const a = analyse(nodes, edges, length);
  if (!a.ok) throw new Error(`${name}: ${[...a.problems, ...a.errors.values()]}`);
  writeFileSync(`${out}/${name}.py`, generateKerasCode(name, a.blocks, a.shapes));
  const { blocks, fields } = receptiveFields(a.blocks, a.shapes);
  const rows = (f: Field) => ({ per: f.per, lo: [...f.lo].map((x, i) => (x > f.hi[i] ? -1 : x)), hi: [...f.hi] });
  report.push({ name, length, layers: blocks.filter((b) => b.type !== "Input").map((b) => ({ name: b.name, ...rows(fields.get(b.id)!) })) });
}
const data = JSON.parse(readFileSync(`${site}/data.json`, "utf8"));
for (const m of data.models.filter((x: { codeHref: string }) => /^assets\/.*\.py$/.test(x.codeHref)))
  for (const length of m.id === "SpectralUNet" ? [101] : [101, 174]) {
    const g = importPython(readFileSync(`${site}/${m.codeHref}`, "utf8"), length);
    add(`${m.codeHref.split("/").pop().replace(/\.py$/, "")}_${length}`, g.nodes, g.edges, length);
  }

type Step = [type: string, params?: Params];
const chain = (name: string, length: number, ...steps: Step[]) => {
  const nodes: GraphNode[] = [], edges: GraphEdge[] = [];
  for (const [i, [type, params]] of ([["Input"], ...steps, ["Flatten"], ["Output"]] as Step[]).entries()) {
    nodes.push({ id: String(i), data: { type, name: `n${i}`, params: { ...defaultParams(type), ...params } } });
    if (i) edges.push({ source: String(i - 1), target: String(i) });
  }
  add(name, nodes, edges, length);
};
const conv = (kernel_size: number, more: Params = {}): Step => ["Conv1D", { filters: 3, kernel_size, padding: "same", ...more }];
chain("stride", 97, conv(7), conv(4, { strides: 3 }), conv(5), conv(2, { strides: 2 }), conv(3));
chain("valid", 97, conv(7, { padding: "valid", strides: 2 }), conv(4, { padding: "valid", strides: 3 }), conv(5, { padding: "valid" }));
chain("dilation", 97, conv(3), conv(3, { dilation_rate: 2 }), conv(3, { dilation_rate: 4 }), conv(5, { dilation_rate: 3, padding: "valid" }));
chain("causal", 97, conv(5, { padding: "causal" }), conv(4, { padding: "causal", strides: 2 }), conv(3, { padding: "causal", dilation_rate: 3 }));
chain("pooling", 97, conv(5), ["MaxPooling1D", { pool_size: 3, strides: 2, padding: "same" }], conv(3), ["AveragePooling1D", { pool_size: 4 }], conv(3));
chain("transpose", 60, conv(3, { strides: 2 }), ["Conv1DTranspose", { filters: 3, kernel_size: 5, strides: 2, padding: "same" }], ["Conv1DTranspose", { filters: 2, kernel_size: 4, strides: 3, padding: "valid" }], conv(3, { strides: 3 }));
chain("transpose_gap", 40, ["Conv1DTranspose", { filters: 3, kernel_size: 2, strides: 3, padding: "same" }], ["Conv1DTranspose", { filters: 3, kernel_size: 4, strides: 1, padding: "same" }]);
chain("resize", 60, conv(3), ["AveragePooling1D", { pool_size: 3 }], conv(3), ["UpSampling1D", { size: 2 }], ["ZeroPadding1D", { padding: 3 }], conv(4, { padding: "valid" }), ["Cropping1D", { cropping: 2 }]);
chain("multi", 80, ["MultiScaleConv1D", {}], ["MaxPooling1D", { pool_size: 2 }], ["MultiScaleConv1D", { kernel_sizes: "3, 9", filters: "2", merge: "Add", padding: "causal" }], conv(3));
chain("reshape", 60, conv(3), ["Reshape", { target_shape: "-1, 9" }], conv(3), ["Flatten"], ["Reshape", { target_shape: "-1, 1" }], conv(4));
chain("sequence", 40, conv(3), ["LSTM", { units: 3, return_sequences: true }], conv(3));
chain("attention", 40, conv(3), ["MultiHeadAttention", {}], conv(3));
chain("permute", 40, conv(3), ["Permute"], conv(2));
writeFileSync(`${out}/fields.json`, JSON.stringify(report));
console.log(report.length, "networks written");
