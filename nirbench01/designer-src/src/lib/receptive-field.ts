/**
 * Which channels of the original spectrum can influence each value of a layer.
 *
 * Every layer maps rows (positions along the spectrum) to an interval lo..hi of
 * input channels. Working row by row keeps strides, dilation, padding, pooling,
 * upsampling and merged branches exact, also near the ends of the spectrum.
 */
import type { Block } from "./dag-parser";
import { markCount, type Shape } from "./layer-definitions";
import { expand } from "./multi-scale";

export interface Field {
  /** First and last input channel per row, counted from 0. lo > hi means none. */
  lo: Int32Array; hi: Int32Array;
  /** How many consecutive values share a row: the channels, also after Flatten. */
  per: number;
}
export interface Span { lo: number; hi: number }

const NONE = 1 << 30;
const make = (rows: number, per: number): Field => ({ lo: new Int32Array(rows).fill(NONE), hi: new Int32Array(rows).fill(-1), per });
const include = (to: Field, row: number, from: Field, i: number) => {
  if (from.lo[i] < to.lo[row]) to.lo[row] = from.lo[i];
  if (from.hi[i] > to.hi[row]) to.hi[row] = from.hi[i];
};
/** Each output row reads the input rows first(i)..last(i); rows outside are padding. */
function windows(f: Field, rows: number, per: number, first: (i: number) => number, last: (i: number) => number, step = 1): Field {
  const out = make(rows, per);
  for (let i = 0; i < rows; i++) for (let j = first(i), end = last(i); j <= end; j += step) if (j >= 0 && j < f.lo.length) include(out, i, f, j);
  return out;
}
export function wholeSpan(f: Field): Span {
  let lo = NONE, hi = -1;
  for (let i = 0; i < f.lo.length; i++) { lo = Math.min(lo, f.lo[i]); hi = Math.max(hi, f.hi[i]); }
  return { lo, hi };
}
/** Every output row reads all of the input. */
function everything(f: Field, rows: number, per: number): Field {
  const out = make(rows, per), { lo, hi } = wholeSpan(f);
  out.lo.fill(lo); out.hi.fill(hi);
  return out;
}
/** The same values, cut into rows of another width. */
function regroup(f: Field, rows: number, per: number): Field {
  if (per === f.per) return f;
  return windows(f, rows, per, (i) => Math.floor(i * per / f.per), (i) => Math.floor(((i + 1) * per - 1) / f.per));
}
const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);

function next(b: Block, inputs: Field[], shapes: Shape[], out: Shape): Field {
  const f = inputs[0], p = b.params, num = (k: string) => Number(p[k]);
  const rows = out.length === 2 ? out[0] : 1, per = out[out.length - 1], length = shapes[0]?.[0];
  const vector = shapes[0]?.length === 1;
  switch (b.type) {
    case "Conv1D": case "SeparableConv1D": case "MaxPooling1D": case "AveragePooling1D": {
      const pool = b.type.includes("Pooling"), size = num(pool ? "pool_size" : "kernel_size"), stride = num("strides") || size;
      const gap = Number(p.dilation_rate ?? 1), extent = gap * (size - 1) + 1;
      const pad = p.padding === "same" ? Math.floor(Math.max((rows - 1) * stride + extent - length, 0) / 2) : p.padding === "causal" ? extent - 1 : 0;
      return windows(f, rows, per, (i) => i * stride - pad, (i) => i * stride - pad + extent - 1, gap);
    }
    case "Conv1DTranspose": {
      const size = num("kernel_size"), stride = num("strides");
      const cut = p.padding === "same" ? Math.floor(Math.max(size - stride, 0) / 2) : 0;
      return windows(f, rows, per, (i) => Math.ceil((i + cut - size + 1) / stride), (i) => Math.floor((i + cut) / stride));
    }
    case "UpSampling1D": return windows(f, rows, per, (i) => Math.floor(i / num("size")), (i) => Math.floor(i / num("size")));
    case "SpectralUNetNearestResize1D": return windows(f, rows, per, (i) => Math.floor(i * length / rows), (i) => Math.floor(i * length / rows));
    case "ZeroPadding1D": return windows(f, rows, per, (i) => i - num("padding"), (i) => i - num("padding"));
    case "Cropping1D": return windows(f, rows, per, (i) => i + num("cropping"), (i) => i + num("cropping"));
    case "MarkLayer": {
      const count = markCount(length, num("fraction")), mark = (i: number) => Math.round(i * (length - 1) / Math.max(count - 1, 1));
      return windows(f, rows, per, mark, mark);
    }
    case "_PatchEmbedding1D": {
      const size = Math.ceil(length / num("patch_num")), shift = p.use_cls_token ? 1 : 0;
      return windows(f, rows, per, (i) => (i < shift ? 0 : (i - shift) * size), (i) => (i < shift ? -1 : (i - shift + 1) * size - 1));
    }
    case "ClsPool": return windows(f, 1, per, () => 0, () => 0);
    case "GlobalAveragePooling1D": case "GlobalMaxPooling1D": case "Permute": case "TransformerBlock": case "_TransformerEncoderBlock": case "Output":
      return everything(f, rows, per);
    case "Dense": return vector ? everything(f, 1, per) : { ...f, per };
    case "LSTM": case "GRU": {
      if (!p.return_sequences || p.bidirectional) return everything(f, rows, per);
      const past = make(rows, per);
      for (let i = 0; i < rows; i++) { if (i) include(past, i, past, i - 1); include(past, i, f, i); }
      return past;
    }
    case "MultiHeadAttention": {
      const all = everything(f, rows, per);
      if (inputs[1]) for (let i = 0; i < rows; i++) { all.lo[i] = f.lo[i]; all.hi[i] = f.hi[i]; const s = wholeSpan(inputs[1]); all.lo[i] = Math.min(all.lo[i], s.lo); all.hi[i] = Math.max(all.hi[i], s.hi); }
      return all;
    }
    case "Flatten": return f;
    case "Reshape": return out.length === 1 ? f : regroup(f, rows, per);
    case "LayerNormalization": return vector ? everything(f, 1, per) : f;
    case "Activation": return vector && p.activation === "softmax" ? everything(f, 1, per) : f;
    case "Concatenate": case "Add": case "Subtract": case "Multiply": case "Average": case "Maximum": {
      const along = b.type === "Concatenate" && (vector || Number(p.axis) === 1);
      const width = inputs.reduce((g, x) => gcd(g, x.per), 0);
      const parts = vector ? inputs.map((x, i) => regroup(x, shapes[i][0] / width, width)) : inputs;
      const joined = make(along ? parts.reduce((s, x) => s + x.lo.length, 0) : parts[0].lo.length, vector ? width : per);
      let at = 0;
      for (const x of parts) { for (let i = 0; i < x.lo.length; i++) include(joined, along ? at + i : i, x, i); at += x.lo.length; }
      return joined;
    }
    default: return f; // works on each position separately
  }
}

export interface Fields { blocks: Block[]; shapes: Map<string, Shape>; fields: Map<string, Field> }

export function receptiveFields(blocks: Block[], shapes: Map<string, Shape>): Fields {
  const full = expand(blocks, shapes), fields = new Map<string, Field>();
  for (const b of full.blocks) {
    const out = full.shapes.get(b.id);
    if (!out) continue;
    if (b.type === "Input") { const lo = Int32Array.from({ length: out[0] }, (_, i) => i); fields.set(b.id, { lo, hi: lo, per: 1 }); continue; }
    const inputs = b.inputs.map((id) => fields.get(id));
    if (inputs.every((x) => x)) fields.set(b.id, next(b, inputs as Field[], b.inputs.map((id) => full.shapes.get(id)!), out));
  }
  return { ...full, fields };
}

/** Channels covered by the best-placed row, so padding at the ends does not count. */
export function fieldSize(f: Field): number {
  let size = 0;
  for (let i = 0; i < f.lo.length; i++) size = Math.max(size, f.hi[i] - f.lo[i] + 1);
  return size;
}

const CONVOLUTIONS = new Set(["Conv1D", "SeparableConv1D", "Conv1DTranspose"]);
/** Distinct sizes over all convolutions, smallest first. */
export function convolutionSizes({ blocks, fields }: Fields): number[] {
  const sizes = blocks.filter((b) => CONVOLUTIONS.has(b.type) && fields.has(b.id)).map((b) => fieldSize(fields.get(b.id)!));
  return [...new Set(sizes)].sort((a, b) => a - b);
}
