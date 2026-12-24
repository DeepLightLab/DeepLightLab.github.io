/**
 * Open a Keras model file (.py) in the browser.
 *
 * There is no Python here. A small interpreter runs the builder function from
 * the file (plain Python: calls, loops, branches, comprehensions, f-strings)
 * with stand-ins for Keras layers that record the graph as it is built.
 * Custom layer classes are matched by name to the blocks in
 * layer-definitions.ts; their bodies are never run.
 */
import { parser } from "@lezer/python";
import type { SyntaxNode } from "@lezer/common";
import sources from "./custom-sources.json";
import {
  ACTIVATIONS, INITIALIZERS, defaultParams, inputCountError, layerDefinitions, paramError, showShape,
  type Params, type ParamValue, type Shape,
} from "./layer-definitions";
import type { GraphEdge, GraphNode } from "./dag-parser";
import { collapse } from "./multi-scale";

export interface ImportedModel { name: string; builder: string; nodes: GraphNode[]; edges: GraphEdge[]; warnings: string[] }
export class PythonError extends Error {}

/* eslint-disable @typescript-eslint/no-explicit-any -- values of an untyped language */
type Value = any;

class Ref { path: string; constructor(path: string) { this.path = path; } get last() { return this.path.split(".").pop()!; } }
class Tensor { id: string; shape: Shape; constructor(id: string, shape: Shape) { this.id = id; this.shape = shape; } }
class LayerInstance { type: string; params: Params; name: string; constructor(type: string, params: Params, name: string) { this.type = type; this.params = params; this.name = name; } }
class ModelValue { input: Tensor; output: Tensor; name: string; constructor(i: Tensor, o: Tensor, name: string) { this.input = i; this.output = o; this.name = name; } }
class Sequential { layers: Value[]; name: string; constructor(layers: Value[], name: string) { this.layers = layers; this.name = name; } }
class Regularizer { l2: number; constructor(l2: number) { this.l2 = l2; } }
class Marks { fraction: number; constructor(fraction: number) { this.fraction = fraction; } }
class ActivationOf { name: string; constructor(name: string) { this.name = name; } }
class PyClass { name: string; node: SyntaxNode; constructor(name: string, node: SyntaxNode) { this.name = name; this.node = node; } }
interface Parameter { name: string; fallback?: Value; kind: "normal" | "keyword" | "args" | "kwargs" }
class PyFunction {
  name: string; parameters: Parameter[]; body: SyntaxNode; scope: Scope; node: SyntaxNode; lambda: boolean;
  constructor(name: string, parameters: Parameter[], body: SyntaxNode, scope: Scope, node: SyntaxNode, lambda = false) {
    this.name = name; this.parameters = parameters; this.body = body; this.scope = scope; this.node = node; this.lambda = lambda;
  }
}
class Scope {
  vars = new Map<string, Value>(); parent?: Scope;
  constructor(parent?: Scope) { this.parent = parent; }
  get(name: string): Value {
    if (this.vars.has(name)) return this.vars.get(name);
    if (this.parent) return this.parent.get(name);
    throw new PythonError(`"${name}" is not defined.`);
  }
}
class Return { value: Value; constructor(value: Value) { this.value = value; } }
const BREAK = Symbol("break"), CONTINUE = Symbol("continue");
type Signal = Return | typeof BREAK | typeof CONTINUE | undefined;
type Kwargs = Map<string, Value>;

const LAYER_ALIASES: Record<string, string> = {
  Convolution1D: "Conv1D", SeparableConvolution1D: "SeparableConv1D", Convolution1DTranspose: "Conv1DTranspose",
  MaxPool1D: "MaxPooling1D", AvgPool1D: "AveragePooling1D", GlobalAvgPool1D: "GlobalAveragePooling1D", GlobalMaxPool1D: "GlobalMaxPooling1D",
};
const FUNCTIONAL: Record<string, string> = { concatenate: "Concatenate", add: "Add", subtract: "Subtract", multiply: "Multiply", average: "Average", maximum: "Maximum" };
/** Options the designer does not show, with the value that changes nothing. */
const HARMLESS: Record<string, Value[]> = {
  data_format: ["channels_last", null], bias_initializer: ["zeros", null], bias_regularizer: [null], activity_regularizer: [null],
  kernel_constraint: [null], bias_constraint: [null], kernel_regularizer: [null], axis: [-1], center: [true], scale: [true], seed: [null],
  noise_shape: [null], keepdims: [false], attention_axes: [null], recurrent_dropout: [0], max_value: [null], threshold: [0],
  negative_slope: [0], approximate: [false], trainable: [true], dtype: [null, "float32"], input_shape: [], return_state: [false],
  go_backwards: [false], stateful: [false], unroll: [false], activation: ["tanh", null], pad_to_multiple: [true], depthwise_initializer: ["glorot_uniform"],
  pointwise_initializer: ["glorot_uniform"], beta_initializer: ["zeros"], gamma_initializer: ["ones"], moving_mean_initializer: ["zeros"], moving_variance_initializer: ["ones"],
};
const DERIVED = new Set(["embed_dim", "input_dim", "n_channels"]);

const childrenOf = (node: SyntaxNode): SyntaxNode[] => { const out: SyntaxNode[] = []; for (let c = node.firstChild; c; c = c.nextSibling) if (c.name === "Subscript") out.push(...childrenOf(c)); else if (c.name !== "Comment") out.push(c); return out; };
export const snake = (type: string) => type.replace(/^_/, "").replace(/(.)([A-Z][a-z]+)/g, "$1_$2").replace(/([a-z])([A-Z])/g, "$1_$2").toLowerCase();

class Interpreter {
  src: string; globals = new Scope(); length: number;
  nodes: GraphNode[] = []; edges: GraphEdge[] = []; warnings = new Set<string>();
  shared = new Map<LayerInstance, string>(); counters = new Map<string, number>(); budget = 400000; depth = 0;
  constructor(src: string, length: number) { this.src = src; this.length = length; }

  text(node: SyntaxNode) { return this.src.slice(node.from, node.to); }
  fail(message: string, node?: SyntaxNode): never {
    const line = node ? ` (line ${this.src.slice(0, node.from).split("\n").length})` : "";
    throw new PythonError(message + line);
  }

  // -------------------------------------------------------------- statements
  block(node: SyntaxNode, scope: Scope): Signal {
    for (const s of childrenOf(node)) {
      if (s.name === ":") continue;
      const signal = this.statement(s, scope);
      if (signal) return signal;
    }
  }
  statement(node: SyntaxNode, scope: Scope): Signal {
    if (--this.budget < 0) this.fail("The file takes too long to run. Check it for an endless loop.", node);
    const c = childrenOf(node);
    switch (node.name) {
      case "⚠": return this.fail("Python syntax error", node);
      case "ExpressionStatement": this.expr(c[0], scope); return;
      case "ReturnStatement": return new Return(c[1] ? this.list(c.slice(1), scope) : null);
      case "PassStatement": case "ScopeStatement": case "TypeDefinition": case ";": return;
      case "BreakStatement": return BREAK;
      case "ContinueStatement": return CONTINUE;
      case "AssignStatement": this.assignment(c, scope); return;
      case "UpdateStatement": {
        const value = this.binary(this.text(c[1]).slice(0, -1), this.expr(c[0], scope), this.expr(c[2], scope), node);
        this.assign(c[0], value, scope); return;
      }
      case "IfStatement": {
        for (let i = 0; i < c.length; i++) {
          const word = this.text(c[i]);
          if (c[i].name === "if" || c[i].name === "elif") { if (this.truth(this.expr(c[i + 1], scope))) return this.block(c[i + 2], scope); i += 2; }
          else if (word === "else") return this.block(c[i + 1], scope);
        }
        return;
      }
      case "ForStatement": {
        const at = c.findIndex((x) => x.name === "in");
        const bodyAt = c.findIndex((x) => x.name === "Body");
        const targets = c.slice(1, at).filter((x) => x.name !== ",");
        for (const item of this.iterate(this.list(c.slice(at + 1, bodyAt), scope), node)) {
          if (--this.budget < 0) this.fail("The file takes too long to run.", node);
          this.unpack(targets, item, scope);
          const s = this.block(c[bodyAt], scope);
          if (s === BREAK) return;
          if (s instanceof Return) return s;
        }
        const other = c.findIndex((x) => x.name === "else");
        return other > 0 ? this.block(c[other + 1], scope) : undefined;
      }
      case "WhileStatement":
        while (this.truth(this.expr(c[1], scope))) {
          if (--this.budget < 0) this.fail("The file takes too long to run. Check it for an endless loop.", node);
          const s = this.block(c[2], scope);
          if (s === BREAK) break;
          if (s instanceof Return) return s;
        }
        return;
      case "WithStatement": return this.block(c.find((x) => x.name === "Body")!, scope);
      case "TryStatement": {
        const bodies = c.filter((x) => x.name === "Body");
        const handler = c.findIndex((x) => x.name === "except");
        try { return this.block(bodies[0], scope); }
        catch (error) {
          if (handler < 0 || !(error instanceof PythonError)) throw error;
          return this.block(c.slice(handler).find((x) => x.name === "Body")!, scope);
        }
      }
      case "RaiseStatement": {
        const e = c[1] ? this.expr(c[1], scope) : null;
        throw new PythonError(e?.message ?? "The builder raised an error.");
      }
      case "AssertStatement": if (!this.truth(this.expr(c[1], scope))) this.fail("An assert in the builder failed", node); return;
      case "FunctionDefinition": this.define(node, scope); return;
      case "ClassDefinition": { const name = this.text(c[1]); scope.vars.set(name, new PyClass(name, node)); return; }
      case "DecoratedStatement": return this.statement(c[c.length - 1], scope);
      case "ImportStatement": this.importing(c, scope); return;
      case "StatementGroup": return this.block(node, scope);
      default: return this.fail(`This Python statement is not supported: ${this.text(node).split("\n")[0].slice(0, 60)}`, node);
    }
  }
  importing(c: SyntaxNode[], scope: Scope) {
    const parts = c.map((x) => this.text(x));
    const from = parts[0] === "from";
    const at = from ? parts.indexOf("import") : 0;
    const module = from ? parts.slice(1, at).join("") : "";
    let path = "";
    const bind = (full: string, alias?: string) => {
      const name = alias ?? (from ? full : full.split(".")[0]);
      scope.vars.set(name, new Ref(from ? `${module}.${full}` : alias ? full : name));
    };
    for (let i = at + 1; i < parts.length; i++) {
      if (parts[i] === "(" || parts[i] === ")") continue;
      if (parts[i] === "as") { bind(path, parts[++i]); path = ""; }
      else if (parts[i] === ",") { if (path) bind(path); path = ""; }
      else path += parts[i];
    }
    if (path) bind(path);
  }
  define(node: SyntaxNode, scope: Scope) {
    const c = childrenOf(node);
    const name = this.text(c.find((x) => x.name === "VariableName")!);
    const list = c.find((x) => x.name === "ParamList")!, body = c.find((x) => x.name === "Body")!;
    scope.vars.set(name, new PyFunction(name, this.parameters(list, scope), body, scope, node));
  }
  parameters(list: SyntaxNode, scope: Scope): Parameter[] {
    const out: Parameter[] = [];
    let kind: "normal" | "keyword" = "normal", star = "";
    const c = childrenOf(list);
    for (let i = 0; i < c.length; i++) {
      const t = this.text(c[i]);
      if (t === "*" || t === "**") { star = t; kind = "keyword"; }
      else if (c[i].name === "VariableName") {
        const p: Parameter = { name: t, kind: star === "*" ? "args" : star === "**" ? "kwargs" : kind };
        let j = i + 1;
        if (c[j]?.name === "TypeDef") j++;
        if (c[j]?.name === "AssignOp") { p.fallback = this.expr(c[j + 1], scope); i = j + 1; } else i = j - 1;
        out.push(p); star = "";
      } else if (t === ",") star = "";
    }
    return out;
  }
  assignment(c: SyntaxNode[], scope: Scope) {
    const ops = c.map((x, i) => (x.name === "AssignOp" ? i : -1)).filter((i) => i >= 0);
    if (!ops.length) return; // bare annotation
    const value = this.list(c.slice(ops[ops.length - 1] + 1), scope);
    let start = 0;
    for (const op of ops) {
      const raw = c.slice(start, op).filter((x) => x.name !== "TypeDef");
      const targets = raw.filter((x) => x.name !== ",");
      if (raw.length > 1) this.unpack(targets, value, scope); else this.assign(targets[0], value, scope);
      start = op + 1;
    }
  }
  unpack(targets: SyntaxNode[], value: Value, scope: Scope) {
    if (targets.length === 1) return this.assign(targets[0], value, scope);
    const items = this.iterate(value, targets[0]);
    const star = targets.findIndex((t) => this.text(t).startsWith("*"));
    if (star < 0 && items.length !== targets.length) this.fail("Unpacking needs the same number of values", targets[0]);
    targets.forEach((t, i) => this.assign(t, items[i], scope));
  }
  assign(target: SyntaxNode, value: Value, scope: Scope) {
    if (target.name === "VariableName") scope.vars.set(this.text(target), value);
    else if (["TupleExpression", "ArrayExpression", "ParenthesizedExpression"].includes(target.name))
      this.unpack(childrenOf(target).filter((x) => !/^[()[\],]$/.test(x.name)), value, scope);
    else if (target.name === "MemberExpression") {
      const c = childrenOf(target), object = this.expr(c[0], scope);
      if (c[1].name !== "[") this.fail("Setting attributes is not supported", target);
      const key = this.expr(c[2], scope);
      if (object instanceof Map) object.set(key, value);
      else if (Array.isArray(object)) object[key < 0 ? object.length + key : key] = value;
      else this.fail("Cannot assign to this value", target);
    } else this.fail("This assignment is not supported", target);
  }

  // -------------------------------------------------------------- expressions
  /** "a, b" without brackets is a tuple. */
  list(nodes: SyntaxNode[], scope: Scope): Value {
    if (nodes.length === 1) return this.expr(nodes[0], scope);
    return nodes.filter((x) => x.name !== ",").map((x) => this.expr(x, scope));
  }
  truth(v: Value): boolean {
    if (Array.isArray(v)) return v.length > 0;
    if (v instanceof Map || v instanceof Set) return v.size > 0;
    if (v instanceof Tensor) this.fail("A layer output cannot be used as a condition.");
    return Boolean(v);
  }
  iterate(v: Value, node?: SyntaxNode): Value[] {
    if (Array.isArray(v)) return [...v];
    if (typeof v === "string") return [...v];
    if (v instanceof Map) return [...v.keys()];
    if (v instanceof Set) return [...v];
    return this.fail("This value cannot be looped over", node);
  }
  str(v: Value): string {
    if (v === null || v === undefined) return "None";
    if (typeof v === "boolean") return v ? "True" : "False";
    if (v instanceof Ref) return v.last;
    if (Array.isArray(v)) return `(${v.map((x) => (typeof x === "string" ? `'${x}'` : this.str(x))).join(", ")})`;
    return String(v);
  }
  equal(a: Value, b: Value): boolean {
    if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => this.equal(x, b[i]));
    if (a instanceof Ref && b instanceof Ref) return a.path === b.path;
    return (a ?? null) === (b ?? null);
  }
  expr(node: SyntaxNode, scope: Scope): Value {
    if (--this.budget < 0) this.fail("The file takes too long to run.", node);
    const c = childrenOf(node);
    switch (node.name) {
      case "Number": return Number(this.text(node).replace(/_/g, ""));
      case "Boolean": return this.text(node) === "True";
      case "None": return null;
      case "Ellipsis": return new Ref("...");
      case "String": return this.string(this.text(node));
      case "FormatString": return this.format(node, scope);
      case "ContinuedString": return c.map((x) => this.expr(x, scope)).join("");
      case "VariableName": {
        const name = this.text(node);
        try { return scope.get(name); } catch { if (BUILTINS.has(name)) return new Ref(name); return this.fail(`"${name}" is not defined`, node); }
      }
      case "ParenthesizedExpression": return this.expr(c[1], scope);
      case "TupleExpression": case "ArrayExpression": case "SetExpression": {
        const out: Value[] = [];
        for (let i = 0; i < c.length; i++) {
          if (/^[()[\]{},]$/.test(c[i].name)) continue;
          if (this.text(c[i]) === "*") out.push(...this.iterate(this.expr(c[++i], scope), node)); else out.push(this.expr(c[i], scope));
        }
        return node.name === "SetExpression" ? new Set(out) : out;
      }
      case "DictionaryExpression": {
        const out = new Map<Value, Value>();
        const items = c.filter((x) => !/^[{},:]$/.test(x.name));
        for (let i = 0; i < items.length; i += 2) {
          if (this.text(items[i]) === "**") for (const [k, v] of this.expr(items[i + 1], scope) as Map<Value, Value>) out.set(k, v);
          else out.set(this.expr(items[i], scope), this.expr(items[i + 1], scope));
        }
        return out;
      }
      case "ArrayComprehensionExpression": case "ComprehensionExpression": case "SetComprehensionExpression": case "DictionaryComprehensionExpression":
        return this.comprehension(node, c, scope);
      case "ConditionalExpression": return this.truth(this.expr(c[2], scope)) ? this.expr(c[0], scope) : this.expr(c[4], scope);
      case "UnaryExpression": {
        const op = this.text(c[0]), v = this.expr(c[1], scope);
        return op === "not" ? !this.truth(v) : op === "-" ? -v : +v;
      }
      case "BinaryExpression": {
        const op = c.slice(1, -1).map((x) => this.text(x)).join(" ");
        const left = this.expr(c[0], scope);
        if (op === "and") return this.truth(left) ? this.expr(c[c.length - 1], scope) : left;
        if (op === "or") return this.truth(left) ? left : this.expr(c[c.length - 1], scope);
        // a < b < c parses as (a < b) < c
        if (/^(<|>|<=|>=|==|!=)$/.test(op) && c[0].name === "BinaryExpression" && /^(<|>|<=|>=|==|!=)$/.test(this.text(childrenOf(c[0])[1])))
          return left && this.binary(op, this.expr(childrenOf(c[0])[2], scope), this.expr(c[2], scope), node);
        return this.binary(op, left, this.expr(c[c.length - 1], scope), node);
      }
      case "LambdaExpression": {
        const list = c.find((x) => x.name === "ParamList");
        return new PyFunction("lambda", list ? this.parameters(list, scope) : [], c[c.length - 1], scope, node, true);
      }
      case "NamedExpression": { const v = this.expr(c[2], scope); this.assign(c[0], v, scope); return v; }
      case "MemberExpression": return this.member(node, c, scope);
      case "CallExpression": {
        const { args, kwargs } = this.args(c[1], scope);
        if (c[0].name === "MemberExpression") {
          const m = childrenOf(c[0]);
          if (m[1].name === ".") {
            const object = this.expr(m[0], scope);
            if (!(object instanceof Ref)) return this.method(object, this.text(m[2]), args, kwargs, node);
          }
        }
        return this.call(this.expr(c[0], scope), args, kwargs, node);
      }
      default: return this.fail(`This Python expression is not supported: ${this.text(node).slice(0, 60)}`, node);
    }
  }
  string(raw: string): string {
    const m = /^([a-zA-Z]*)("""|'''|"|')([\s\S]*)\2$/.exec(raw)!;
    if (/r/i.test(m[1])) return m[3];
    return m[3].replace(/\\(\n|.)/g, (_, x: string) => ({ n: "\n", t: "\t", "\n": "" } as Record<string, string>)[x] ?? x);
  }
  format(node: SyntaxNode, scope: Scope): string {
    const start = /^[a-zA-Z]*("""|'''|"|')/.exec(this.text(node))![0].length;
    const end = node.to - (this.text(node).slice(0, start).replace(/^[a-zA-Z]*/, "").length);
    let out = "", at = node.from + start;
    const plain = (to: number) => this.src.slice(at, to).replace(/\{\{/g, "{").replace(/\}\}/g, "}").replace(/\\n/g, "\n");
    for (const r of childrenOf(node)) {
      if (r.name !== "FormatReplacement") continue;
      out += plain(r.from);
      const parts = childrenOf(r).filter((x) => !/^[{}]$/.test(x.name));
      let v = this.str(this.expr(parts[0], scope));
      const spec = parts.find((x) => x.name === "FormatSpec");
      const pad = spec && /^:0(\d+)d?$/.exec(this.text(spec));
      if (pad) v = v.padStart(Number(pad[1]), "0");
      out += v; at = r.to;
    }
    return out + plain(end);
  }
  comprehension(node: SyntaxNode, c: SyntaxNode[], scope: Scope): Value {
    const inner = c.filter((x) => !/^[()[\]{}]$/.test(x.name));
    const first = inner.findIndex((x) => x.name === "for");
    const dict = node.name === "DictionaryComprehensionExpression";
    const out: Value[] = [], map = new Map<Value, Value>();
    const run = (i: number, s: Scope): void => {
      if (i >= inner.length) {
        if (dict) map.set(this.expr(inner[0], s), this.expr(inner[2], s)); else out.push(this.expr(inner[0], s));
        return;
      }
      if (inner[i].name === "if") { if (this.truth(this.expr(inner[i + 1], s))) run(i + 2, s); return; }
      const at = inner.findIndex((x, j) => j > i && x.name === "in");
      const targets = inner.slice(i + 1, at).filter((x) => x.name !== ",");
      for (const item of this.iterate(this.expr(inner[at + 1], s), node)) { const t = new Scope(s); this.unpack(targets, item, t); run(at + 2, t); }
    };
    run(first, scope);
    return dict ? map : node.name === "SetComprehensionExpression" ? new Set(out) : out;
  }
  args(node: SyntaxNode, scope: Scope): { args: Value[]; kwargs: Kwargs } {
    const args: Value[] = [], kwargs: Kwargs = new Map();
    const c = childrenOf(node).filter((x) => x.name !== "(" && x.name !== ")");
    // f(x for x in y)
    if (c.some((x) => x.name === "for")) return { args: [this.comprehension(node, childrenOf(node), scope)], kwargs };
    for (let i = 0; i < c.length; i++) {
      if (c[i].name === ",") continue;
      const t = this.text(c[i]);
      if (t === "*") args.push(...this.iterate(this.expr(c[++i], scope), node));
      else if (t === "**") for (const [k, v] of this.expr(c[++i], scope) as Map<string, Value>) kwargs.set(k, v);
      else if (c[i + 1]?.name === "AssignOp") { kwargs.set(t, this.expr(c[i + 2], scope)); i += 2; }
      else args.push(this.expr(c[i], scope));
    }
    return { args, kwargs };
  }
  binary(op: string, a: Value, b: Value, node: SyntaxNode): Value {
    if (a instanceof Tensor || b instanceof Tensor) {
      const type = ({ "+": "Add", "-": "Subtract", "*": "Multiply" } as Record<string, string>)[op];
      if (type && a instanceof Tensor && b instanceof Tensor) return this.apply(new LayerInstance(type, defaultParams(type), ""), [a, b], node);
      if (op === "is" || op === "is not") return (a === b) === (op === "is");
      return this.fail("Only +, - and * between two layer outputs are supported. Use Keras layers instead", node);
    }
    switch (op) {
      case "+": return Array.isArray(a) ? [...a, ...b] : a + b;
      case "-": return a - b;
      case "*": {
        const [seq, k] = typeof b === "number" ? [a, b] : [b, a];
        if (Array.isArray(seq)) return Array.from({ length: Math.max(0, k) }, () => seq).flat(1);
        return typeof seq === "string" ? seq.repeat(Math.max(0, k)) : a * b;
      }
      case "/": case "//": case "%":
        if (b === 0) this.fail("Division by zero", node);
        return op === "/" ? a / b : op === "//" ? Math.floor(a / b) : ((a % b) + b) % b;
      case "**": return a ** b;
      case "==": return this.equal(a, b);
      case "!=": return !this.equal(a, b);
      case "<": return a < b; case ">": return a > b; case "<=": return a <= b; case ">=": return a >= b;
      case "is": return this.equal(a, b);
      case "is not": return !this.equal(a, b);
      case "in": case "not in": {
        const has = typeof b === "string" ? b.includes(a) : this.iterate(b, node).some((x) => this.equal(x, a));
        return has === (op === "in");
      }
      case "|": return a; // type unions such as int | None
      default: return this.fail(`Operator ${op} is not supported`, node);
    }
  }
  member(node: SyntaxNode, c: SyntaxNode[], scope: Scope): Value {
    const object = this.expr(c[0], scope);
    if (c[1].name === ".") {
      const key = this.text(c[2]);
      if (object instanceof Ref) {
        if (object.path === "math" && key === "pi") return Math.PI;
        return new Ref(`${object.path}.${key}`);
      }
      if (object instanceof Tensor && key === "shape") return [null, ...object.shape];
      if (object instanceof ModelValue && (key === "input" || key === "output" || key === "name")) return object[key];
      return this.fail(`Attribute "${key}" is not supported here`, node);
    }
    const inside = c.slice(2, -1);
    if (inside.some((x) => x.name === ":")) {
      if (object instanceof Tensor) return this.fail("Slicing a layer output is not supported. Use a Keras layer instead", node);
      const bounds: (number | undefined)[] = [undefined, undefined, undefined];
      let k = 0;
      for (const x of inside) if (x.name === ":") k++; else bounds[k] = this.expr(x, scope) ?? undefined;
      const step = bounds[2] ?? 1, base = typeof object === "string" ? [...object] : [...object];
      const cut = step < 0 ? base.reverse() : base.slice(bounds[0], bounds[1]);
      const out = cut.filter((_: Value, i: number) => i % Math.abs(step) === 0);
      return typeof object === "string" ? out.join("") : out;
    }
    const key = this.list(inside, scope);
    if (object instanceof Ref) return object; // typing: Optional[int]
    if (object instanceof Map) { if (!object.has(key)) this.fail(`Key ${this.str(key)} not found`, node); return object.get(key); }
    if (Array.isArray(object) || typeof object === "string") {
      const v = object[key < 0 ? object.length + key : key];
      if (v === undefined) this.fail("Index out of range", node);
      return v;
    }
    return this.fail("This value cannot be indexed", node);
  }

  // -------------------------------------------------------------- calls
  call(f: Value, args: Value[], kwargs: Kwargs, node: SyntaxNode): Value {
    if (f instanceof PyFunction) return this.invoke(f, args, kwargs, node);
    if (f instanceof LayerInstance) {
      kwargs.delete("training"); kwargs.delete("mask");
      for (const k of ["query", "value", "inputs"]) if (kwargs.has(k)) args.push(kwargs.get(k));
      if (f.type === "MultiHeadAttention") return this.apply(f, args[1] && args[1] !== args[0] ? [args[0], args[1]] : [args[0]], node);
      return this.apply(f, Array.isArray(args[0]) ? args[0] : [args[0]], node);
    }
    if (f instanceof Sequential) return f.layers.reduce((x, layer) => this.call(layer, [x], new Map(), node), args[0]);
    if (f instanceof PyClass) return this.instantiateClass(f, args, kwargs, node);
    if (f instanceof Ref) return this.library(f, args, kwargs, node);
    return this.fail("This value cannot be called", node);
  }
  bind(parameters: Parameter[], args: Value[], kwargs: Kwargs, name: string, node: SyntaxNode): Map<string, Value> {
    const out = new Map<string, Value>(), rest = new Map(kwargs);
    let i = 0;
    for (const p of parameters) {
      if (p.kind === "args") { out.set(p.name, args.slice(i)); i = args.length; }
      else if (p.kind === "kwargs") { out.set(p.name, new Map(rest)); rest.clear(); }
      else if (p.kind === "normal" && i < args.length) out.set(p.name, args[i++]);
      else if (rest.has(p.name)) { out.set(p.name, rest.get(p.name)); rest.delete(p.name); }
      else if (p.fallback !== undefined) out.set(p.name, p.fallback);
      else this.fail(`${name}() is missing the argument "${p.name}"`, node);
    }
    if (i < args.length || rest.size) this.fail(`${name}() got an unexpected argument${rest.size ? ` "${[...rest.keys()][0]}"` : ""}`, node);
    return out;
  }
  invoke(f: PyFunction, args: Value[], kwargs: Kwargs, node: SyntaxNode): Value {
    if (f.name === "_evenly_spaced_marks") return new Marks(args[1]);
    if (++this.depth > 200) this.fail("Too many nested calls", node);
    const scope = new Scope(f.scope);
    for (const [k, v] of this.bind(f.parameters, args, kwargs, f.name, node)) scope.vars.set(k, v);
    try {
      if (f.lambda) return this.expr(f.body, scope);
      const s = this.block(f.body, scope);
      return s instanceof Return ? s.value : null;
    } finally { this.depth--; }
  }
  method(o: Value, name: string, args: Value[], kwargs: Kwargs, node: SyntaxNode): Value {
    if (o instanceof Sequential && name === "add") { o.layers.push(args[0]); return null; }
    if (o instanceof ModelValue && ["compile", "summary", "build"].includes(name)) return null;
    if (typeof o === "string") {
      switch (name) {
        case "lower": return o.toLowerCase(); case "upper": return o.toUpperCase(); case "strip": return o.trim();
        case "startswith": return o.startsWith(args[0]); case "endswith": return o.endsWith(args[0]);
        case "replace": return o.split(args[0]).join(args[1]); case "join": return this.iterate(args[0], node).join(o);
        case "split": return args.length ? o.split(args[0]) : o.trim().split(/\s+/);
        case "format": { let i = 0; return o.replace(/\{(\w*)\}/g, (_, k: string) => this.str(k === "" ? args[i++] : /^\d+$/.test(k) ? args[Number(k)] : kwargs.get(k))); }
      }
    }
    if (Array.isArray(o)) {
      switch (name) {
        case "append": o.push(args[0]); return null; case "extend": o.push(...this.iterate(args[0], node)); return null;
        case "insert": o.splice(args[0], 0, args[1]); return null; case "copy": return [...o]; case "reverse": o.reverse(); return null;
        case "pop": return o.splice(args.length ? args[0] : -1, 1)[0]; case "index": return o.findIndex((x) => this.equal(x, args[0]));
      }
    }
    if (o instanceof Map) {
      switch (name) {
        case "get": return o.has(args[0]) ? o.get(args[0]) : args[1] ?? null; case "items": return [...o.entries()]; case "keys": return [...o.keys()];
        case "values": return [...o.values()]; case "copy": return new Map(o); case "update": for (const [k, v] of args[0]) o.set(k, v); return null;
        case "pop": { const v = o.get(args[0]) ?? args[1] ?? null; o.delete(args[0]); return v; }
      }
    }
    if (o instanceof Set && name === "add") { o.add(args[0]); return null; }
    return this.fail(`Method .${name}() is not supported here`, node);
  }
  library(f: Ref, args: Value[], kwargs: Kwargs, node: SyntaxNode): Value {
    const [root] = f.path.split("."), last = f.last;
    if (f.path === last || root === "math") {
      switch (last) {
        case "int": return Math.trunc(Number(args[0] ?? 0)); case "float": return Number(args[0] ?? 0);
        case "str": return this.str(args[0]); case "bool": return this.truth(args[0]);
        case "len": return args[0] instanceof Map || args[0] instanceof Set ? args[0].size : args[0].length;
        case "range": {
          const [a, b, s] = args.length === 1 ? [0, args[0], 1] : [args[0], args[1], args[2] ?? 1];
          if (!s || Math.abs((b - a) / s) > 1e5) this.fail("This range is too long", node);
          const out: number[] = []; for (let i = a; s > 0 ? i < b : i > b; i += s) out.push(i); return out;
        }
        case "enumerate": { const from = args[1] ?? kwargs.get("start") ?? 0; return this.iterate(args[0], node).map((x, i) => [i + from, x]); }
        case "zip": { const l = args.map((x) => this.iterate(x, node)); return Array.from({ length: Math.min(...l.map((x) => x.length)) }, (_, i) => l.map((x) => x[i])); }
        case "tuple": case "list": return args.length ? this.iterate(args[0], node) : [];
        case "set": return new Set(args.length ? this.iterate(args[0], node) : []);
        case "dict": return new Map([...(args[0] ?? []), ...kwargs]);
        case "reversed": return this.iterate(args[0], node).reverse();
        case "sorted": { const l = this.iterate(args[0], node).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)); return kwargs.get("reverse") ? l.reverse() : l; }
        case "min": return Math.min(...(args.length > 1 ? args : this.iterate(args[0], node)));
        case "max": return Math.max(...(args.length > 1 ? args : this.iterate(args[0], node)));
        case "sum": return this.iterate(args[0], node).reduce((a, b) => a + b, 0);
        case "prod": return this.iterate(args[0], node).reduce((a, b) => a * b, 1);
        case "any": return this.iterate(args[0], node).some((x) => this.truth(x));
        case "all": return this.iterate(args[0], node).every((x) => this.truth(x));
        case "abs": return Math.abs(args[0]);
        case "round": {
          const k = 10 ** (args[1] ?? 0), x = args[0] * k, r = Math.round(x);
          return (Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r) / k; // half to even, as in Python
        }
        case "print": return null; case "callable": return args[0] instanceof PyFunction || args[0] instanceof Ref;
        case "isinstance": return this.isInstance(args[0], args[1]);
        case "ceil": return Math.ceil(args[0]); case "floor": return Math.floor(args[0]); case "sqrt": return Math.sqrt(args[0]);
        case "log2": return Math.log2(args[0]); case "log": return args[1] ? Math.log(args[0]) / Math.log(args[1]) : Math.log(args[0]);
        case "isfinite": return Number.isFinite(args[0]); case "pow": return args[0] ** args[1];
      }
      if (/(Error|Exception)$/.test(last)) return { message: this.str(args[0] ?? last) };
    }
    if (!/^(tensorflow|tf|keras)(\.|$)/.test(f.path)) this.fail(`${f.path}() is not supported in the designer`, node);
    if (last === "Input") return this.input(args, kwargs, node);
    if (last === "Model") {
      const input = args[0] ?? kwargs.get("inputs"), output = args[1] ?? kwargs.get("outputs");
      const one = (v: Value) => (Array.isArray(v) ? (v.length === 1 ? v[0] : this.fail("The model must have one input and one output", node)) : v);
      return new ModelValue(one(input), one(output), kwargs.get("name") ?? "");
    }
    if (last === "Sequential") return new Sequential([...(args[0] ?? kwargs.get("layers") ?? [])], kwargs.get("name") ?? "");
    if (/regularizers\./.test(f.path)) {
      if (/^l2$/i.test(last)) return new Regularizer(Number(args[0] ?? kwargs.get("l2") ?? kwargs.get("l") ?? 0.01));
      return this.fail(`Only L2 regularization is supported, not ${last}`, node);
    }
    if (/initializers\./.test(f.path)) {
      const name = snake(last);
      if (!INITIALIZERS.includes(name)) this.fail(`Initializer ${last} is not available in the designer`, node);
      if (kwargs.get("seed") != null) this.warnings.add("Fixed initializer seeds were dropped.");
      return name;
    }
    if (/(\.|^)(nn|activations|activations)\./.test(f.path) && ACTIVATIONS.includes(alias(last))) {
      if (args[0] instanceof ActivationOf) return new ActivationOf(alias(last));
      return this.apply(new LayerInstance("Activation", { activation: alias(last) }, ""), [args[0]], node);
    }
    if (last === "name_scope") return null;
    if (FUNCTIONAL[last]) return this.call(this.layer(FUNCTIONAL[last], [], kwargs, node), args, new Map(), node);
    const type = LAYER_ALIASES[last] ?? last;
    if (type === "Bidirectional") {
      const inner = args[0] ?? kwargs.get("layer");
      if (!(inner instanceof LayerInstance) || !("bidirectional" in inner.params)) return this.fail("Bidirectional works with LSTM and GRU only", node);
      return new LayerInstance(inner.type, { ...inner.params, bidirectional: true }, kwargs.get("name") ?? "");
    }
    if (type === "ELU" || type === "Softmax") return new LayerInstance("Activation", { activation: type.toLowerCase() }, kwargs.get("name") ?? "");
    if (layerDefinitions[type] && !layerDefinitions[type].custom && !["Output"].includes(type)) return this.layer(type, args, kwargs, node);
    return this.fail(`${last} is not available in the designer`, node);
  }
  isInstance(v: Value, kinds: Value): boolean {
    return (Array.isArray(kinds) ? kinds : [kinds]).some((k) => {
      switch ((k as Ref).last) {
        case "bool": return typeof v === "boolean"; case "int": case "Integral": return typeof v === "boolean" || Number.isInteger(v);
        case "float": return typeof v === "number" && !Number.isInteger(v); case "Real": case "Number": return typeof v === "number";
        case "str": return typeof v === "string"; case "tuple": case "list": case "Sequence": case "Iterable": return Array.isArray(v);
        case "dict": return v instanceof Map; default: return false;
      }
    });
  }

  // -------------------------------------------------------------- recording
  input(args: Value[], kwargs: Kwargs, node: SyntaxNode): Tensor {
    if (this.nodes.some((x) => x.data.type === "Input")) this.fail("The model must have one input", node);
    const shape: Value[] = args[0] ?? kwargs.get("shape");
    if (!Array.isArray(shape) || shape[0] !== this.length || shape.length > 2 || (shape[1] ?? 1) !== 1)
      this.fail(`The input must be one spectrum, (features, 1). This model uses ${this.str(shape)}`, node);
    if (shape.length === 1) this.warnings.add("The input (features,) was changed to (features, 1), the shape the benchmark uses. The network itself is the same.");
    return this.record("Input", {}, kwargs.get("name") ?? "spectrum", [], [this.length, 1]);
  }
  record(type: string, params: Params, name: string, inputs: Tensor[], shape: Shape): Tensor {
    const id = `n${this.nodes.length + 1}`;
    this.nodes.push({ id, data: { type, name, params } });
    for (const t of inputs) this.edges.push({ source: t.id, target: id });
    return new Tensor(id, shape);
  }
  value(def: { key: string; type: string }, v: Value, owner: string, node: SyntaxNode): ParamValue {
    if (def.key === "activation") {
      if (v === null) return "linear";
      if (v instanceof PyFunction) v = this.invoke(v, [new ActivationOf("linear")], new Map(), node);
      const name = v instanceof ActivationOf ? v.name : alias(v instanceof Ref ? v.last : String(v));
      if (!ACTIVATIONS.includes(name)) this.fail(`Activation ${name} is not available in the designer`, node);
      return name;
    }
    if (def.key === "kernel_initializer") {
      const name = snake(v instanceof Ref ? v.last : String(v));
      if (!INITIALIZERS.includes(name)) this.fail(`Initializer ${name} is not available in the designer`, node);
      return name;
    }
    if (def.key === "target_shape") {
      // Keep the shape valid for every spectrum length.
      return (v as number[]).map((d) => (d === this.length && !v.includes(-1) ? -1 : d)).join(", ");
    }
    if (def.key === "use_positional_encoding") return v === true || String(v).toLowerCase() === "sinusoidal";
    if (Array.isArray(v) && v.length === 1) v = v[0];
    if (v === null) return "";
    if (Array.isArray(v) || typeof v === "object") return this.fail(`${owner}: the value of "${def.key}" is not supported`, node);
    return v;
  }
  layer(type: string, args: Value[], kwargs: Kwargs, node: SyntaxNode): LayerInstance {
    const def = layerDefinitions[type];
    const given = new Map(kwargs);
    args.forEach((a, i) => {
      const key = def.positional?.[i] ?? (type === "Permute" && i === 0 ? "dims" : undefined);
      if (!key) this.fail(`${type}: pass argument ${i + 1} by name`, node);
      given.set(key!, a);
    });
    const name = given.get("name") ?? ""; given.delete("name");
    const params: Params = {};
    // Missing arguments take the Keras default, which can differ from a new block's value.
    for (const d of def.params) {
      if (d.key === "l2") {
        const r = given.get("kernel_regularizer"); given.delete("kernel_regularizer");
        if (r != null && r !== "l2" && !(r instanceof Regularizer)) this.fail("This kernel_regularizer is not supported", node);
        params.l2 = r instanceof Regularizer ? r.l2 : r === "l2" ? 0.01 : 0;
      } else if (given.has(d.key)) { params[d.key] = this.value(d, given.get(d.key), type, node); given.delete(d.key); }
      else if (d.keras !== undefined) params[d.key] = d.keras;
      else if (d.key === "bidirectional") params[d.key] = false;
      else if (def.custom) params[d.key] = d.value;
      else this.fail(`${type} is missing "${d.key}"`, node);
    }
    if (type === "Permute" && !this.equal(given.get("dims"), [2, 1])) this.fail("Permute supports (2, 1) only", node);
    given.delete("dims");
    if (type === "PReLU") {
      if (this.equal(given.get("shared_axes"), [1])) given.delete("shared_axes");
      else if (!given.has("shared_axes")) this.warnings.add("PReLU now shares its slope along the spectrum (one per channel).");
    }
    for (const [k, v] of given) {
      if (def.custom && DERIVED.has(k)) continue;
      if (HARMLESS[k]?.some((ok) => this.equal(ok, v))) continue;
      if (v instanceof PyFunction || typeof v === "object" || !(k in HARMLESS)) this.warnings.add(`${name || type}: the option "${k}" is not in the designer and was dropped.`);
      else this.warnings.add(`${name || type}: ${k}=${this.str(v)} is not in the designer and was reset to the default.`);
    }
    return new LayerInstance(type, params, name);
  }
  instantiateClass(cls: PyClass, args: Value[], kwargs: Kwargs, node: SyntaxNode): LayerInstance {
    const type = cls.name;
    const def = layerDefinitions[type];
    if (!def?.custom) return this.fail(`${type} is a custom class the designer does not know`, node);
    const known = (sources as Record<string, { source: string }>)[type].source;
    if (layerBody(this.text(cls.node)) !== layerBody(known))
      this.warnings.add(`${type} in this file differs from the designer's copy. The download will contain the designer's copy.`);
    const body = childrenOf(cls.node).find((x) => x.name === "Body")!;
    const init = childrenOf(body).find((x) => x.name === "FunctionDefinition" && this.text(childrenOf(x)[1]) === "__init__");
    const given: Kwargs = new Map();
    if (init) {
      const parameters = this.parameters(childrenOf(init).find((x) => x.name === "ParamList")!, this.globals).slice(1);
      const name = kwargs.get("name");
      for (const [k, v] of this.bind(parameters, args, kwargs, type, node)) if (!(v instanceof Map)) given.set(k, v);
      if (name === undefined) given.delete("name"); else given.set("name", name);
    } else for (const [k, v] of kwargs) given.set(k, v);
    if (type === "MarkLayer") {
      const marks = given.get("indices");
      const name = given.get("name") ?? "";
      if (marks instanceof Marks) return new LayerInstance(type, { fraction: marks.fraction }, name);
      if (Array.isArray(marks)) {
        this.warnings.add("The wavelength indices in MarkLayer were replaced by the share they cover. Pass mark_indices when you build the downloaded model.");
        return new LayerInstance(type, { fraction: Number((marks.length / this.length).toFixed(4)) }, name);
      }
      return this.fail("MarkLayer needs wavelength indices", node);
    }
    return this.layer(type, [], given, node);
  }
  apply(layer: LayerInstance, inputs: Value[], node: SyntaxNode): Tensor {
    if (inputs.some((t) => !(t instanceof Tensor))) this.fail(`${layer.type} must be applied to a layer output`, node);
    if (this.shared.has(layer)) this.fail(`Layer "${this.shared.get(layer)}" is used twice. Shared layers are not supported`, node);
    if (this.nodes.length >= 600) this.fail("The model has more than 600 layers", node);
    const base = snake(layer.type);
    let name = layer.name;
    while (!name || (!layer.name && this.nodes.some((x) => x.data.name === name))) {
      const k = (this.counters.get(base) ?? 0) + 1; this.counters.set(base, k); name = `${base}_${k}`;
    }
    this.shared.set(layer, name);
    const bad = paramError(layer.type, layer.params) ?? inputCountError(layer.type, inputs.length);
    if (bad) this.fail(`${name}: ${bad}`, node);
    try { return this.record(layer.type, layer.params, name, inputs, layerDefinitions[layer.type].shape(inputs.map((t) => t.shape), layer.params)); }
    catch (error) { if (error instanceof PythonError) throw error; return this.fail(`${name}: ${(error as Error).message}`, node); }
  }
}

const alias = (name: string) => ({ swish: "silu", None: "linear" } as Record<string, string>)[name] ?? name;
const BUILTINS = new Set(("int float str bool len range enumerate zip tuple list dict set reversed sorted min max sum any all abs round print callable isinstance pow " +
  "ValueError TypeError RuntimeError NotImplementedError Exception KeyError IndexError object property staticmethod super __name__ __file__").split(" "));
/** Code only, so that a reworded docstring or comment does not count as a change. */
const layerBody = (source: string) => source.replace(/("""|''')[\s\S]*?\1/g, "").replace(/#.*$/gm, "").replace(/^@.*$/gm, "").replace(/\s+/g, "");

/** The function that returns the model: build_model, or the last one that builds a Model. */
function findBuilder(run: Interpreter): PyFunction {
  const functions = [...run.globals.vars.values()].filter((v): v is PyFunction => v instanceof PyFunction);
  const named = functions.find((f) => f.name === "build_model");
  if (named) return named;
  const builders = functions.filter((f) => /\b(Model|Sequential)\(/.test(run.text(f.body)) && f.parameters[0] && f.parameters[0].fallback === undefined && f.parameters[0].kind === "normal");
  if (!builders.length) throw new PythonError("No model builder found. The file needs a function that takes the number of spectral features and returns a Keras model.");
  return builders[builders.length - 1];
}

export function importPython(source: string, length: number): ImportedModel {
  const src = source.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const run = new Interpreter(src, length);
  const top = parser.parse(src).topNode;
  for (const s of childrenOf(top)) {
    const definition = ["ImportStatement", "FunctionDefinition", "ClassDefinition", "DecoratedStatement"].includes(s.name);
    try { run.statement(s, run.globals); }
    catch (error) { if (definition || s.name === "⚠") throw error; } // unrelated top-level code
  }
  const builder = findBuilder(run);
  const kwargs: Kwargs = new Map();
  if (builder.parameters.some((p) => p.name === "mark_indices") && !run.globals.vars.has("_evenly_spaced_marks")) {
    kwargs.set("mark_indices", new Marks(0.3));
    run.warnings.add("This model selects wavelengths from training data. The designer uses an evenly spaced 30% as a placeholder. Change the share in the Mark layer, or pass mark_indices when you build the model.");
  }
  let model: Value = run.invoke(builder, [length], kwargs, builder.node);
  if (model instanceof Sequential) {
    const input = run.nodes.length ? model.layers.shift() : run.input([[length, 1]], new Map(), builder.node);
    model = new ModelValue(input, run.call(model, [input], new Map(), builder.node), model.name);
  }
  if (!(model instanceof ModelValue) || !(model.output instanceof Tensor)) throw new PythonError(`${builder.name}() did not return a Keras model.`);

  // Keep what the prediction depends on, then turn the last Dense(1) into the Prediction block.
  const keep = new Set<string>(), todo = [model.output.id];
  while (todo.length) { const id = todo.pop()!; if (keep.has(id)) continue; keep.add(id); for (const e of run.edges) if (e.target === id) todo.push(e.source); }
  if (keep.size < run.nodes.length) run.warnings.add("Layers that do not reach the prediction were left out.");
  const nodes = run.nodes.filter((x) => keep.has(x.id)), edges = run.edges.filter((e) => keep.has(e.source) && keep.has(e.target));
  const last = nodes.find((x) => x.id === model.output.id)!;
  const p = last.data.params;
  if (last.data.type !== "Dense" || p.units !== 1 || model.output.shape.length !== 1)
    throw new PythonError(`The model must end in Dense(1) with one value per spectrum. It ends in ${last.data.type} with output ${showShape(model.output.shape)}.`);
  if (p.activation !== "linear") run.warnings.add(`The last layer used ${p.activation}. The designer sets it to linear for regression.`);
  last.data = { type: "Output", name: last.data.name, params: { use_bias: p.use_bias, kernel_initializer: p.kernel_initializer, l2: p.l2 } };
  return { name: model.name || builder.name, builder: builder.name, ...collapse(nodes, edges), warnings: [...run.warnings] };
}
