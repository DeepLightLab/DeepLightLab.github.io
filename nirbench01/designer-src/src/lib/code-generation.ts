/**
 * Keras code generation (functional API).
 * Adapted from BlockDL's code-generation.ts (MPL-2.0). The result follows the
 * NIRBENCH contract: build_model(input_vector_dimension) returns an uncompiled
 * model with input (features, 1) and one linear output.
 */
import sources from "./custom-sources.json";
import type { Block } from "./dag-parser";
import { expand } from "./multi-scale";
import { layerDefinitions, parseTarget, type ParamValue, type Shape } from "./layer-definitions";

const custom = sources as Record<string, { file: string; helpers: Record<string, string>; source: string }>;
const text = (s: string) => JSON.stringify(s);
const literal = (v: ParamValue) => (typeof v === "boolean" ? (v ? "True" : "False") : typeof v === "number" ? String(v) : text(v));

const RESERVED = new Set(("and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield " +
  "tf np keras layers regularizers name x int float round range max mark_indices input_vector_dimension build_model").split(" "));

// benchmark_newmodel.py names the results folder after the file and refuses the names of the built-in models.
const BUILT_IN = ["1D-CNN_1L_3", "1D-CNN_1N_3", "1D-CNN_3_1", "DeepSpectra", "IPA", "1DInceptionResnet", "MarkSpectra", "ResidualSpectra", "SCNet",
  "Spectraformer", "SpectraTr", "SpectraNet32", "SpectraNet53", "SpectralUNet", "TabPFN35", "TabICLv2", "Causilo15", "PLSRegression"];

/** File name without .py: a valid benchmark model name that no built-in model uses. */
export function fileStem(name: string): string {
  const stem = name.trim().replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "") || "MyModel";
  const site = typeof window === "undefined" ? [] : (window.NIRBENCH_DATA?.models ?? []).map((m) => m.id);
  return [...BUILT_IN, ...site].some((n) => n.toLowerCase() === stem.toLowerCase()) ? `${stem}_custom` : stem;
}

function identifier(name: string, taken: Set<string>): string {
  let base = name.replace(/\W+/g, "_").toLowerCase();
  if (/^\d/.test(base) || !base) base = `t_${base}`;
  if (RESERVED.has(base)) base += "_";
  let out = base;
  for (let i = 2; taken.has(out); i++) out = `${base}_${i}`;
  taken.add(out);
  return out;
}

function argumentsOf(b: Block, source: string, inputShape: Shape | undefined, marks: string): string[] {
  const def = layerDefinitions[b.type];
  const args: string[] = [];
  const p = b.params;
  if (b.type === "Output") args.push("1", 'activation="linear"');
  if (b.type === "Reshape") {
    const target = parseTarget(p.target_shape);
    args.push(`(${target.join(", ")}${target.length === 1 ? "," : ""})`);
  }
  if (b.type === "Permute") args.push("(2, 1)");
  if (b.type === "PReLU" && inputShape?.length === 2) args.push("shared_axes=[1]");
  if (b.type === "MarkLayer") args.push(`indices=${marks}`);
  if (b.type === "TransformerBlock" || b.type === "_TransformerEncoderBlock") args.push(`embed_dim=${source}.shape[-1]`);
  if (b.type === "_PatchEmbedding1D") args.push(`input_dim=${source}.shape[1]`, `n_channels=${source}.shape[-1]`, "pad_to_multiple=True");
  for (const d of def.params) {
    const v = p[d.key];
    if (["target_shape", "fraction", "bidirectional"].includes(d.key)) continue;
    if (d.optional && (v === "" || v === undefined)) continue;
    if (d.keras !== undefined && v === d.keras && !d.always) continue;
    if (d.key === "l2") args.push(`kernel_regularizer=regularizers.l2(${literal(v)})`);
    else if (b.type === "Activation") args.push(literal(v));
    else args.push(`${d.key}=${literal(v)}`);
  }
  return args;
}

function call(head: string, args: string[], tail: string, indent = "    "): string {
  const line = `${indent}${head}(${args.join(", ")})${tail}`;
  if (line.length <= 100) return line;
  return `${indent}${head}(\n${args.map((a) => `${indent}    ${a},`).join("\n")}\n${indent})${tail}`;
}

export function generateKerasCode(modelName: string, design: Block[], designShapes: Map<string, Shape>): string {
  const { blocks, shapes } = expand(design, designShapes);
  const consumers = new Map<string, number>();
  for (const b of blocks) for (const id of b.inputs) consumers.set(id, (consumers.get(id) ?? 0) + 1);
  const variable = new Map<string, string>();
  const taken = new Set<string>(["inputs", "outputs"]);
  const body: string[] = [];
  const markArguments: string[] = [];

  blocks.forEach((b, i) => {
    if (b.type === "Input") {
      variable.set(b.id, "inputs");
      body.push(`    inputs = keras.Input(shape=(input_vector_dimension, 1), name=${text(b.name)})`);
      return;
    }
    const ins = b.inputs.map((id) => variable.get(id)!);
    // "x" is safe only when the very next block is the sole reader.
    const chained = consumers.get(b.id) === 1 && blocks[i + 1]?.inputs.includes(b.id);
    const target = b.type === "Output" ? "outputs" : chained ? "x" : identifier(b.name, taken);
    variable.set(b.id, target);

    let marks = "";
    if (b.type === "MarkLayer") {
      marks = markArguments.length ? `mark_indices_${markArguments.length + 1}` : "mark_indices";
      markArguments.push(marks);
      body.push(
        `    if ${marks} is None:`,
        "        # Placeholder choice. Select wavelengths from your training data for real use.",
        `        ${marks} = _evenly_spaced_marks(${ins[0]}.shape[1], ${literal(b.params.fraction)})`,
      );
    }
    const args = argumentsOf(b, ins[0], shapes.get(b.inputs[0]), marks);
    const named = [...args, `name=${text(b.name)}`];
    const readers = b.type === "MultiHeadAttention" ? `(${ins[0]}, ${ins[1] ?? ins[0]})`
      : ins.length > 1 ? `([${ins.join(", ")}])` : `(${ins[0]})`;
    const prefix = layerDefinitions[b.type].custom ? "" : "layers.";
    if (b.params.bidirectional) {
      body.push(call(`${target} = layers.Bidirectional`, [`layers.${b.type}(${args.join(", ")})`, `name=${text(b.name)}`], readers));
    } else {
      const cls = b.type === "Output" ? "Dense" : b.type;
      body.push(call(`${target} = ${prefix}${cls}`, named, readers));
    }
  });

  // Custom layers, each helper once.
  const pieces = new Map<string, string>();
  const files = new Set<string>();
  for (const b of blocks) {
    const c = layerDefinitions[b.type].custom ? custom[b.type] : undefined;
    if (!c) continue;
    files.add(c.file);
    for (const [name, source] of Object.entries(c.helpers)) pieces.set(name, source);
    pieces.set(b.type, c.source);
  }
  if (markArguments.length)
    pieces.set("_evenly_spaced_marks", [
      "def _evenly_spaced_marks(length: int, fraction: float) -> list[int]:",
      "    count = max(1, int(length * fraction))",
      "    return [round(i * (length - 1) / max(count - 1, 1)) for i in range(count)]",
    ].join("\n"));
  const classes = [...pieces.values()].join("\n\n\n");
  const typing = ["Optional", "Sequence", "Tuple", "Union"].filter((t) => new RegExp(`\\b${t}\\b`).test(classes) || (markArguments.length && (t === "Optional" || t === "Sequence")));

  const signature = ["    input_vector_dimension: int,", "    *,",
    ...markArguments.map((m) => `    ${m}: Optional[Sequence[int]] = None,`),
    `    name: str = ${text(fileStem(modelName))},`];
  const code = body.join("\n");
  const channels = shapes.get(blocks.find((b) => b.type === "Input")!.id)![0];
  const lines = [
    '"""',
    `${fileStem(modelName)} - TensorFlow/Keras model for NIR spectral regression`,
    "",
    "Made with the NIRBENCH-DL model designer.",
    "",
    "IMPORTANT: input_vector_dimension must be the number of spectral channels in",
    `your own data. This model was designed and validated for ${channels}.`,
    "",
    "Data: one sample per row, n spectral channels, then the target in the last",
    "column. The target is not a channel. For a CSV file with one header row:",
    "    import numpy as np",
    '    data = np.loadtxt("my_spectra.csv", delimiter=",", skiprows=1)',
    "    X, y = data[:, :-1, None], data[:, -1:]",
    "    model = build_model(X.shape[1])",
    "",
    "Input:  (batch, input_vector_dimension, 1). Output: (batch, 1).",
    "The builder returns an uncompiled model. Run this file to check it in Keras.",
    "To benchmark it on your computer, copy it to models/newmodel/ and run:",
    `    python benchmark_newmodel.py --model-file ${fileStem(modelName)}.py`,
    ...(files.size ? ["", `Custom layers copied from: ${[...files].join(", ")}`] : []),
    '"""',
    "",
    "from __future__ import annotations",
    "",
    ...(typing.length ? [`from typing import ${typing.join(", ")}`, ""] : []),
    ...(/\bnp\./.test(classes) ? ["import numpy as np"] : []),
    ...(/\btf\./.test(classes) ? ["import tensorflow as tf"] : []),
    "from tensorflow import keras",
    `from tensorflow.keras import layers${/regularizers\./.test(code) ? ", regularizers" : ""}`,
    ...(/\(Layer\)/.test(classes) ? ["from tensorflow.keras.layers import Layer"] : []),
    "",
    '__all__ = ["build_model"]',
    "",
    "",
    ...(classes ? [classes, "", ""] : []),
    "def build_model(",
    ...signature,
    ") -> keras.Model:",
    `    """Build ${fileStem(modelName)} for spectra with input_vector_dimension points."""`,
    "    if input_vector_dimension <= 0:",
    '        raise ValueError("input_vector_dimension must be a positive integer.")',
    "",
    code,
    "",
    "    return keras.Model(inputs=inputs, outputs=outputs, name=name)",
    "",
    "",
    'if __name__ == "__main__":',
    `    channels = ${channels}  # change to the number of spectral channels in your data`,
    "    model = build_model(channels)",
    "    model.summary()",
    "    assert model.input_shape == (None, channels, 1), model.input_shape",
    "    assert model.output_shape == (None, 1), model.output_shape",
    "    assert keras.ops.shape(model(keras.ops.zeros((2, channels, 1)))) == (2, 1)",
    '    print("The model is valid: one spectrum in, one target value out.")',
    "",
  ];
  return lines.join("\n");
}
