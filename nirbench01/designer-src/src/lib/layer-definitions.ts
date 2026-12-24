/**
 * Layer definitions for 1D spectral regression.
 *
 * Adapted from BlockDL's layer-definitions.ts (MPL-2.0): one entry per block,
 * holding its form fields, shape rule, weight count and Keras arguments.
 * Shapes exclude the batch axis: [steps, channels] or [units].
 */
import { branches } from "./multi-scale";

export type ParamValue = string | number | boolean;
export type Params = Record<string, ParamValue>;
export type Shape = number[];
export interface Weights { trainable: number; frozen: number }

export interface ParamDef {
  key: string;
  label: string;
  type: "number" | "select" | "boolean" | "text";
  /** Value given to a newly dropped block. */
  value: ParamValue;
  /** Keras's own default. Equal values are left out of the generated code. */
  keras?: ParamValue;
  min?: number;
  max?: number;
  step?: number;
  integer?: boolean;
  /** Write the argument even when it equals the default. */
  always?: boolean;
  /** Number fields that may be left blank. */
  optional?: boolean;
  options?: string[];
  help?: string;
}

export interface LayerDef {
  label?: string;
  category: Category;
  description: string;
  params: ParamDef[];
  /** Positional argument order of the Keras constructor. */
  positional?: string[];
  inputs: "none" | "one" | "two" | "many" | "attention";
  /** Class emitted from custom-sources.json instead of keras.layers. */
  custom?: boolean;
  shape: (inputs: Shape[], p: Params) => Shape;
  weights?: (inputs: Shape[], p: Params) => Weights;
}

export type Category =
  | "Input / output" | "Convolution" | "Pooling" | "Dense & shape"
  | "Activation" | "Regularization" | "Merge" | "Sequence & attention" | "Benchmark layers";

export const CATEGORY_ORDER: Category[] = [
  "Input / output", "Convolution", "Pooling", "Dense & shape", "Activation",
  "Regularization", "Merge", "Sequence & attention", "Benchmark layers",
];

export const ACTIVATIONS = [
  "linear", "relu", "leaky_relu", "elu", "selu", "gelu", "silu", "mish", "softplus",
  "softsign", "tanh", "sigmoid", "hard_sigmoid", "relu6", "exponential", "softmax",
];
export const INITIALIZERS = [
  "glorot_uniform", "glorot_normal", "he_normal", "he_uniform", "lecun_normal",
  "lecun_uniform", "random_normal", "orthogonal", "zeros",
];

// ---------------------------------------------------------------- field helpers
const int = (key: string, label: string, value: number, keras?: number, more: Partial<ParamDef> = {}): ParamDef =>
  ({ key, label, type: "number", value, keras, min: 1, step: 1, integer: true, ...more });
const real = (key: string, label: string, value: number, keras?: number, more: Partial<ParamDef> = {}): ParamDef =>
  ({ key, label, type: "number", value, keras, step: 0.01, ...more });
const pick = (key: string, label: string, options: string[], value: string, keras = value): ParamDef =>
  ({ key, label, type: "select", options, value, keras });
const flag = (key: string, label: string, value: boolean, keras = value): ParamDef =>
  ({ key, label, type: "boolean", value, keras });

const activation = pick("activation", "Activation", ACTIVATIONS, "linear");
const useBias = flag("use_bias", "Use bias", true);
const kernelInit = pick("kernel_initializer", "Kernel initializer", INITIALIZERS, "glorot_uniform");
const l2 = real("l2", "L2 penalty (kernel)", 0, 0, { min: 0, step: 0.0001, help: "0 turns the penalty off." });
const rate = (value: number) => real("rate", "Rate", value, undefined, { min: 0, max: 0.99, step: 0.05 });
const axis = int("axis", "Axis", -1, -1, { min: -1, max: 2, help: "-1 joins channels, 1 joins along the spectral axis." });

// ---------------------------------------------------------------- shape helpers
const none: Weights = { trainable: 0, frozen: 0 };
const w = (trainable: number, frozen = 0): Weights => ({ trainable, frozen });
const n = (p: Params, key: string) => Number(p[key]);

function steps(name: string, input: Shape): [number, number] {
  if (input.length !== 2)
    throw new Error(`${name} needs a (steps, channels) input but receives a flat vector. Place it before Flatten or global pooling.`);
  return [input[0], input[1]];
}
function windowed(length: number, size: number, stride: number, padding: ParamValue, dilation = 1): number {
  if (padding !== "valid") return Math.ceil(length / stride);
  const out = Math.floor((length - (dilation * (size - 1) + 1)) / stride) + 1;
  if (out < 1) throw new Error(`The window (${size}) is longer than the remaining ${length} spectral points.`);
  return out;
}
const same = (inputs: Shape[]) => inputs[0];
const channels = (s: Shape) => s[s.length - 1];

function sameShapes(inputs: Shape[]): Shape {
  const [a] = inputs;
  if (inputs.some((s) => s.length !== a.length || s.some((d, i) => d !== a[i])))
    throw new Error(`Inputs must have equal shapes; got ${inputs.map(showShape).join(" and ")}.`);
  return a;
}
function attention(d: number, dv: number, heads: number, key: number, value: number, out: number): number {
  return (d + 1) * heads * key + (dv + 1) * heads * key + (dv + 1) * heads * value + (heads * value + 1) * out;
}
function pooling(name: string, global: false | true, description: string): LayerDef {
  if (global)
    return { category: "Pooling", description, params: [], inputs: "one", shape: ([s]) => [steps(name, s)[1]] };
  return {
    category: "Pooling", description, inputs: "one", positional: ["pool_size", "strides", "padding"],
    params: [
      { ...int("pool_size", "Pool size", 2, 2), always: true },
      { ...int("strides", "Strides", 1), value: "", keras: "", optional: true, help: "Blank uses the pool size." },
      pick("padding", "Padding", ["valid", "same"], "valid"),
    ],
    shape: ([s], p) => {
      const [length, c] = steps(name, s);
      return [windowed(length, n(p, "pool_size"), n(p, "strides") || n(p, "pool_size"), p.padding), c];
    },
  };
}
function elementwise(description: string): LayerDef {
  return { category: "Merge", description, params: [], inputs: "many", shape: sameShapes };
}
function recurrent(name: string, gates: (input: number, units: number) => number): LayerDef {
  const count = ([s]: Shape[], p: Params) => gates(s[1], n(p, "units")) * (p.bidirectional ? 2 : 1);
  return {
    category: "Sequence & attention", description: `${name} over the spectral axis`, inputs: "one", positional: ["units"],
    params: [
      int("units", "Units", 32), flag("return_sequences", "Return sequence", false),
      flag("bidirectional", "Bidirectional", false),
      real("dropout", "Dropout", 0, 0, { min: 0, max: 0.99, step: 0.05 }),
    ],
    shape: ([s], p) => {
      const [length] = steps(name, s);
      const units = n(p, "units") * (p.bidirectional ? 2 : 1);
      return p.return_sequences ? [length, units] : [units];
    },
    weights: (i, p) => w(count(i, p)),
  };
}

export const showShape = (s: Shape) => (s.length === 1 ? `(${s[0]},)` : `(${s.join(", ")})`);

// ---------------------------------------------------------------- the blocks
export const layerDefinitions: Record<string, LayerDef> = {
  Input: {
    label: "Spectrum", category: "Input / output", description: "One NIR spectrum: (features, 1)",
    params: [], inputs: "none", shape: () => [],
  },
  Output: {
    label: "Prediction", category: "Input / output", description: "One continuous value: Dense(1, linear)", inputs: "one",
    params: [useBias, kernelInit, l2],
    shape: ([s]) => {
      if (s.length !== 1) throw new Error(`The prediction needs a flat vector but receives ${showShape(s)}. Add Flatten or global pooling first.`);
      return [1];
    },
    weights: ([s], p) => w(s[0] + (p.use_bias ? 1 : 0)),
  },

  Conv1D: {
    category: "Convolution", description: "1D convolution along the spectrum", inputs: "one",
    positional: ["filters", "kernel_size", "strides", "padding"],
    params: [
      int("filters", "Filters", 16), int("kernel_size", "Kernel size", 9), int("strides", "Strides", 1, 1),
      pick("padding", "Padding", ["valid", "same", "causal"], "same", "valid"),
      int("dilation_rate", "Dilation", 1, 1), int("groups", "Groups", 1, 1),
      activation, useBias, kernelInit, l2,
    ],
    shape: ([s], p) => {
      const [length, c] = steps("Conv1D", s);
      const [stride, dilation, groups] = [n(p, "strides"), n(p, "dilation_rate"), n(p, "groups")];
      if (stride > 1 && dilation > 1) throw new Error("Keras does not allow strides and dilation above 1 together.");
      if (c % groups || n(p, "filters") % groups) throw new Error("Input channels and filters must both be divisible by groups.");
      return [windowed(length, n(p, "kernel_size"), stride, p.padding, dilation), n(p, "filters")];
    },
    weights: ([s], p) => w((n(p, "kernel_size") * s[1] / n(p, "groups") + (p.use_bias ? 1 : 0)) * n(p, "filters")),
  },
  MultiScaleConv1D: {
    label: "Multi-scale Conv1D", category: "Convolution", description: "Parallel convolutions with different kernel widths, merged", inputs: "one",
    params: [
      { key: "kernel_sizes", label: "Kernel widths", type: "text", value: "7, 15, 31", help: "One convolution per width." },
      { key: "filters", label: "Filters per branch", type: "text", value: "8, 8, 8", help: "One number per width, or a single number for all." },
      { ...activation, value: "relu" }, pick("padding", "Padding", ["same", "causal"], "same"),
      pick("merge", "Merge", ["Concatenate", "Add", "Average", "Maximum"], "Concatenate"),
    ],
    shape: ([s], p) => {
      const [length] = steps("Multi-scale Conv1D", s), { filters } = branches(p);
      return [length, p.merge === "Concatenate" ? filters.reduce((a, b) => a + b, 0) : filters[0]];
    },
    weights: ([s], p) => { const { widths, filters } = branches(p); return w(widths.reduce((sum, k, i) => sum + (k * s[1] + 1) * filters[i], 0)); },
  },
  SeparableConv1D: {
    category: "Convolution", description: "Depthwise then 1×1 convolution, with few weights", inputs: "one",
    positional: ["filters", "kernel_size", "strides", "padding"],
    params: [
      int("filters", "Filters", 16), int("kernel_size", "Kernel size", 9), int("strides", "Strides", 1, 1),
      pick("padding", "Padding", ["valid", "same"], "same", "valid"),
      int("depth_multiplier", "Depth multiplier", 1, 1), activation, useBias,
    ],
    shape: ([s], p) => [windowed(steps("SeparableConv1D", s)[0], n(p, "kernel_size"), n(p, "strides"), p.padding), n(p, "filters")],
    weights: ([s], p) => {
      const deep = s[1] * n(p, "depth_multiplier");
      return w(n(p, "kernel_size") * deep + (deep + (p.use_bias ? 1 : 0)) * n(p, "filters"));
    },
  },
  Conv1DTranspose: {
    category: "Convolution", description: "Learned upsampling along the spectrum", inputs: "one",
    positional: ["filters", "kernel_size", "strides", "padding"],
    params: [
      int("filters", "Filters", 16), int("kernel_size", "Kernel size", 3), int("strides", "Strides", 1, 1),
      pick("padding", "Padding", ["valid", "same"], "same", "valid"), activation, useBias, kernelInit, l2,
    ],
    shape: ([s], p) => {
      const [length] = steps("Conv1DTranspose", s);
      const [k, stride] = [n(p, "kernel_size"), n(p, "strides")];
      return [length * stride + (p.padding === "valid" ? Math.max(k - stride, 0) : 0), n(p, "filters")];
    },
    weights: ([s], p) => w((n(p, "kernel_size") * s[1] + (p.use_bias ? 1 : 0)) * n(p, "filters")),
  },

  MaxPooling1D: pooling("MaxPooling1D", false, "Largest value in each window"),
  AveragePooling1D: pooling("AveragePooling1D", false, "Mean value in each window"),
  GlobalAveragePooling1D: pooling("GlobalAveragePooling1D", true, "Mean over all spectral points, per channel"),
  GlobalMaxPooling1D: pooling("GlobalMaxPooling1D", true, "Maximum over all spectral points, per channel"),
  UpSampling1D: {
    category: "Pooling", description: "Repeat each spectral point", inputs: "one", positional: ["size"],
    params: [int("size", "Size", 2, 2)],
    shape: ([s], p) => { const [length, c] = steps("UpSampling1D", s); return [length * n(p, "size"), c]; },
  },

  Dense: {
    category: "Dense & shape", description: "Fully connected layer", inputs: "one", positional: ["units", "activation"],
    params: [int("units", "Units", 64), { ...activation, value: "relu" }, useBias, kernelInit, l2],
    shape: ([s], p) => [...s.slice(0, -1), n(p, "units")],
    weights: ([s], p) => w((channels(s) + (p.use_bias ? 1 : 0)) * n(p, "units")),
  },
  Flatten: {
    category: "Dense & shape", description: "Join steps and channels into one vector", params: [], inputs: "one",
    shape: ([s]) => [s.reduce((a, b) => a * b, 1)],
  },
  Reshape: {
    category: "Dense & shape", description: "Change the shape and keep the values", inputs: "one", positional: ["target_shape"],
    params: [{ key: "target_shape", label: "Target shape", type: "text", value: "-1, 1", help: "One or two sizes. Use -1 for the one that follows the spectrum length." }],
    shape: ([s], p) => {
      const target = parseTarget(p.target_shape);
      const total = s.reduce((a, b) => a * b, 1);
      const known = target.filter((d) => d !== -1).reduce((a, b) => a * b, 1);
      const out = target.map((d) => (d === -1 ? total / known : d));
      if (out.some((d) => !Number.isInteger(d)) || out.reduce((a, b) => a * b, 1) !== total)
        throw new Error(`${showShape(s)} cannot be reshaped to (${target.join(", ")}).`);
      return out;
    },
  },
  Permute: {
    category: "Dense & shape", description: "Swap the spectral and channel axes", params: [], inputs: "one",
    shape: ([s]) => { const [length, c] = steps("Permute", s); return [c, length]; },
  },
  ZeroPadding1D: {
    category: "Dense & shape", description: "Add zeros at both ends of the spectrum", inputs: "one", positional: ["padding"],
    params: [int("padding", "Points per side", 1, 1, { min: 0 })],
    shape: ([s], p) => { const [length, c] = steps("ZeroPadding1D", s); return [length + 2 * n(p, "padding"), c]; },
  },
  Cropping1D: {
    category: "Dense & shape", description: "Remove points from both ends", inputs: "one", positional: ["cropping"],
    params: [int("cropping", "Points per side", 1, 1, { min: 0 })],
    shape: ([s], p) => {
      const [length, c] = steps("Cropping1D", s);
      const out = length - 2 * n(p, "cropping");
      if (out < 1) throw new Error("Cropping removes the whole spectrum.");
      return [out, c];
    },
  },

  Activation: {
    category: "Activation", description: "Apply a non-linearity", inputs: "one", positional: ["activation"],
    params: [{ ...activation, value: "relu", keras: undefined }], shape: same,
  },
  ReLU: { category: "Activation", description: "Rectified linear unit", params: [], inputs: "one", shape: same },
  LeakyReLU: {
    category: "Activation", description: "ReLU with a small negative slope", inputs: "one", positional: ["negative_slope"],
    params: [real("negative_slope", "Negative slope", 0.3, 0.3, { min: 0 })], shape: same,
  },
  PReLU: {
    category: "Activation", description: "ReLU with a learned slope per channel", params: [], inputs: "one", shape: same,
    weights: ([s]) => w(channels(s)),
  },

  BatchNormalization: {
    category: "Regularization", description: "Normalize each channel over the batch", inputs: "one",
    params: [
      real("momentum", "Momentum", 0.99, 0.99, { min: 0, max: 0.9999 }),
      real("epsilon", "Epsilon", 0.001, 0.001, { min: 1e-12, step: 0.0001 }),
    ],
    shape: same, weights: ([s]) => w(2 * channels(s), 2 * channels(s)),
  },
  LayerNormalization: {
    category: "Regularization", description: "Normalize channels within each sample", inputs: "one",
    params: [real("epsilon", "Epsilon", 0.001, 0.001, { min: 1e-12, step: 0.0001 })],
    shape: same, weights: ([s]) => w(2 * channels(s)),
  },
  Dropout: { category: "Regularization", description: "Randomly drop values in training", params: [rate(0.2)], positional: ["rate"], inputs: "one", shape: same },
  SpatialDropout1D: {
    category: "Regularization", description: "Randomly drop whole channels in training", params: [rate(0.2)], positional: ["rate"], inputs: "one",
    shape: ([s]) => steps("SpatialDropout1D", s),
  },
  GaussianNoise: {
    category: "Regularization", description: "Add noise in training", inputs: "one", positional: ["stddev"],
    params: [real("stddev", "Standard deviation", 0.01, undefined, { min: 0 })], shape: same,
  },

  Concatenate: {
    category: "Merge", description: "Join branches along one axis", params: [axis], positional: ["axis"], inputs: "many",
    shape: (inputs, p) => {
      const rank = inputs[0].length;
      const at = n(p, "axis") === -1 ? rank - 1 : n(p, "axis") - 1;
      if (at < 0 || at >= rank) throw new Error(`Axis ${p.axis} does not exist for ${showShape(inputs[0])}.`);
      if (inputs.some((s) => s.length !== rank || s.some((d, i) => i !== at && d !== inputs[0][i])))
        throw new Error(`Inputs only differ along the joined axis; got ${inputs.map(showShape).join(" and ")}.`);
      return inputs[0].map((d, i) => (i === at ? inputs.reduce((sum, s) => sum + s[i], 0) : d));
    },
  },
  Add: elementwise("Sum branches (residual connection)"),
  Subtract: { ...elementwise("First branch minus the second"), inputs: "two" },
  Multiply: elementwise("Multiply branches (gating)"),
  Average: elementwise("Mean of branches"),
  Maximum: elementwise("Largest value across branches"),

  LSTM: recurrent("LSTM", (i, u) => 4 * ((i + u) * u + u)),
  GRU: recurrent("GRU", (i, u) => 3 * ((i + u) * u + 2 * u)),
  MultiHeadAttention: {
    category: "Sequence & attention", description: "Self-attention, or attention from the first input to the second", inputs: "attention",
    positional: ["num_heads", "key_dim", "value_dim", "dropout"],
    params: [
      int("num_heads", "Heads", 4), int("key_dim", "Size per head", 16),
      { ...int("value_dim", "Value size per head", 1), value: "", keras: "", optional: true, help: "Blank uses the size per head." },
      real("dropout", "Dropout", 0, 0, { min: 0, max: 0.99, step: 0.05 }),
      { ...int("output_shape", "Output channels", 1), value: "", keras: "", optional: true, help: "Blank keeps the input channels." },
    ],
    shape: (inputs, p) => {
      const [length, c] = steps("MultiHeadAttention", inputs[0]);
      if (inputs[1]) steps("MultiHeadAttention", inputs[1]);
      return [length, n(p, "output_shape") || c];
    },
    weights: (inputs, p) => {
      const d = inputs[0][1];
      return w(attention(d, (inputs[1] ?? inputs[0])[1], n(p, "num_heads"), n(p, "key_dim"), n(p, "value_dim") || n(p, "key_dim"), n(p, "output_shape") || d));
    },
  },

  // ------------------------------------------------ custom classes from assets/
  ParametricGELU: {
    label: "Parametric GELU", category: "Benchmark layers", custom: true, inputs: "one", positional: ["epsilon"],
    description: "GELU with learned mean and width per channel (SpectraNet)",
    params: [real("epsilon", "Epsilon", 1e-6, 1e-6, { min: 0, step: 1e-6 })],
    shape: ([s]) => steps("ParametricGELU", s), weights: ([s]) => w(2 * s[1]),
  },
  MarkLayer: {
    label: "Mark layer", category: "Benchmark layers", custom: true, inputs: "one",
    description: "Keep selected wavelengths only (MarkSpectra)",
    params: [real("fraction", "Share of wavelengths", 0.3, undefined, {
      min: 0.01, max: 1, step: 0.05,
      help: "Used only when no indices are passed: the generated builder then takes evenly spaced wavelengths. Pass mark_indices chosen from your training data to follow the paper.",
    })],
    shape: ([s], p) => { const [length, c] = steps("MarkLayer", s); return [markCount(length, n(p, "fraction")), c]; },
  },
  TransformerBlock: {
    label: "Transformer block", category: "Benchmark layers", custom: true, inputs: "one",
    description: "Attention and MLP with positional encoding (Spectraformer)",
    params: [
      int("num_heads", "Heads", 2, 2), real("mlp_ratio", "MLP ratio", 4, 4, { min: 0.1, step: 0.5 }),
      real("attn_dropout", "Attention dropout", 0, 0, { min: 0, max: 0.99, step: 0.05 }),
      real("mlp_dropout", "MLP dropout", 0, 0, { min: 0, max: 0.99, step: 0.05 }),
      flag("use_positional_encoding", "Positional encoding", true),
    ],
    shape: ([s], p) => {
      const [, c] = steps("TransformerBlock", s);
      if (c % n(p, "num_heads")) throw new Error(`The ${c} input channels must be divisible by the number of heads.`);
      return s;
    },
    weights: ([s], p) => {
      const d = s[1], h = n(p, "num_heads"), m = Math.round(d * n(p, "mlp_ratio"));
      return w(4 * d + attention(d, d, h, d / h, d / h, d) + (d + 1) * m + (m + 1) * d);
    },
  },
  _PatchEmbedding1D: {
    label: "Patch embedding", category: "Benchmark layers", custom: true, inputs: "one",
    description: "Cut the spectrum into embedded patches (SpectraTr)",
    params: [
      int("patch_num", "Patches", 40), int("embed_dim", "Embedding size", 64),
      { ...flag("use_cls_token", "Class token", true), keras: undefined }, pick("pos_embedding", "Position embedding", ["gaussian_fixed", "learned"], "gaussian_fixed", ""),
      real("pos_stddev", "Position std. dev.", 0.02, undefined, { min: 0 }),
      real("dropout", "Dropout", 0, undefined, { min: 0, max: 0.99, step: 0.05 }),
      real("l2_reg", "L2 penalty", 0, undefined, { min: 0, step: 0.0001 }),
    ],
    shape: ([s], p) => { steps("Patch embedding", s); return [n(p, "patch_num") + (p.use_cls_token ? 1 : 0), n(p, "embed_dim")]; },
    weights: ([s], p) => {
      const e = n(p, "embed_dim"), patches = n(p, "patch_num"), cls = p.use_cls_token ? 1 : 0;
      const position = (patches + cls) * e, learned = p.pos_embedding === "learned";
      return w((Math.ceil(s[0] / patches) * s[1] + 1) * e + cls * e + (learned ? position : 0), learned ? 0 : position);
    },
  },
  _TransformerEncoderBlock: {
    label: "Transformer encoder", category: "Benchmark layers", custom: true, inputs: "one",
    description: "Pre-norm attention and MLP (SpectraTr)",
    params: [
      int("num_heads", "Heads", 4), int("dim_head", "Size per head", 16), int("mlp_dim", "MLP size", 128),
      real("dropout", "Dropout", 0, undefined, { min: 0, max: 0.99, step: 0.05 }),
      real("attn_dropout", "Attention dropout", 0, undefined, { min: 0, max: 0.99, step: 0.05 }),
      real("l2_reg", "L2 penalty", 0, undefined, { min: 0, step: 0.0001 }),
    ],
    shape: ([s]) => steps("Transformer encoder", s),
    weights: ([s], p) => {
      const d = s[1], k = n(p, "dim_head"), m = n(p, "mlp_dim");
      return w(4 * d + attention(d, d, n(p, "num_heads"), k, k, d) + (d + 1) * m + (m + 1) * d);
    },
  },
  ClsPool: {
    label: "Class token pool", category: "Benchmark layers", custom: true, params: [], inputs: "one",
    description: "Keep the first token only (SpectraTr)", shape: ([s]) => [steps("Class token pool", s)[1]],
  },
  SpectralUNetNearestResize1D: {
    label: "Resize to match", category: "Benchmark layers", custom: true, params: [], inputs: "two",
    description: "Resize the first input to the length of the second (SpectralUNet)",
    shape: ([a, b]) => [steps("Resize to match", b)[0], steps("Resize to match", a)[1]],
  },
  SpectralUNetSoftplus: {
    label: "Softplus (U-Net)", category: "Benchmark layers", custom: true, params: [], inputs: "one",
    description: "Softplus with a linear branch above 20 (SpectralUNet)", shape: same,
  },
};

// ---------------------------------------------------------------- lookups
export const markCount = (length: number, fraction: number) => Math.max(1, Math.floor(length * fraction));

/** A list such as "7, 15, 31". */
export function parseList(value: ParamValue, label: string): number[] {
  const parts = String(value).replace(/[()[\]]/g, "").split(/[,;\s]+/).filter(Boolean).map(Number);
  if (!parts.length || parts.some((d) => !Number.isInteger(d) || d < 1)) throw new Error(`${label} needs whole numbers above 0, separated by commas.`);
  return parts;
}

export function parseTarget(value: ParamValue): number[] {
  const parts = String(value).replace(/[()[\]\s]/g, "").split(",").filter(Boolean).map(Number);
  if (!parts.length || parts.length > 2 || parts.some((d) => !Number.isInteger(d) || (d < 1 && d !== -1)) || parts.filter((d) => d === -1).length > 1)
    throw new Error("Target shape needs one or two whole numbers, with at most one -1.");
  return parts;
}

export const labelOf = (type: string) => layerDefinitions[type]?.label ?? type;

export function defaultParams(type: string): Params {
  return Object.fromEntries(layerDefinitions[type].params.map((p) => [p.key, p.value]));
}

/** First problem with the block's own settings, or null. */
export function paramError(type: string, params: Params): string | null {
  for (const d of layerDefinitions[type].params) {
    const v = params[d.key];
    if (d.type !== "number") continue;
    if (v === "" || v === undefined) {
      if (d.optional) continue;
      return `${d.label} needs a value.`;
    }
    const x = Number(v);
    if (!Number.isFinite(x)) return `${d.label} must be a number.`;
    if (d.integer && !Number.isInteger(x)) return `${d.label} must be a whole number.`;
    if (d.min !== undefined && x < d.min) return `${d.label} must be at least ${d.min}.`;
    if (d.max !== undefined && x > d.max) return `${d.label} must be at most ${d.max}.`;
  }
  return null;
}

export function inputCountError(type: string, count: number): string | null {
  const rule = layerDefinitions[type].inputs;
  if (rule === "none") return count ? "The spectrum takes no input." : null;
  if (!count) return "Connect an input to this block.";
  if (rule === "one" && count > 1) return "This block takes one input. Join branches with a Merge block first.";
  if (rule === "two" && count !== 2) return "This block needs exactly two inputs.";
  if (rule === "many" && count < 2) return "Connect at least two inputs.";
  if (rule === "attention" && count > 2) return "Attention takes one or two inputs.";
  return null;
}

export { none as noWeights };
