// Open every model with the designer engine and write what it would download.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { analyse } from "../src/lib/dag-parser";
import { generateKerasCode } from "../src/lib/code-generation";
import { importPython } from "../src/lib/python-import";

const [site, out] = process.argv.slice(2);
const data = JSON.parse(readFileSync(`${site}/data.json`, "utf8"));
const lengths = [...new Set<number>(data.datasets.map((d: { features: number }) => d.features))].sort((a, b) => a - b);
mkdirSync(out, { recursive: true });
const report: unknown[] = [];
let failed = 0;
for (const m of data.models.filter((x: { codeHref: string }) => /^assets\/.*\.py$/.test(x.codeHref))) {
  try {
    const src = readFileSync(`${site}/${m.codeHref}`, "utf8");
    const g = importPython(src, 700);
    const a = analyse(g.nodes, g.edges, 700);
    if (!a.ok) throw new Error(JSON.stringify([a.problems, [...a.errors]]));
    const code = generateKerasCode(g.name, a.blocks, a.shapes);
    const again = importPython(code, 700);
    const b = analyse(again.nodes, again.edges, 700);
    if (generateKerasCode(again.name, b.blocks, b.shapes) !== code) throw new Error("reopened download differs");
    const counts = Object.fromEntries(lengths.map((l) => { const r = analyse(g.nodes, g.edges, l); return [l, r.ok ? r.total : [...r.errors.values()]]; }));
    const file = m.codeHref.split("/").pop();
    writeFileSync(`${out}/${file}`, code);
    report.push({ id: m.id, file, builder: g.builder, counts, shapes: Object.fromEntries(a.blocks.map((x) => [x.name, a.shapes.get(x.id)])) });
    console.log("ok ", m.id, `${g.nodes.length} blocks`, a.total, g.warnings);
  } catch (e) { failed++; console.log("BAD", m.id, (e as Error).message); }
}
writeFileSync(`${out}/report.json`, JSON.stringify(report));
process.exit(failed ? 1 : 0);
