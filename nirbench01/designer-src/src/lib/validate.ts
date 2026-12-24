/** Final check of a finished model, on the design and on the file it downloads. */
import { generateKerasCode } from "./code-generation";
import { analyse, type Analysis } from "./dag-parser";
import { importPython } from "./python-import";

export interface Check { label: string; ok: boolean; details: string[] }

export function validateModel(modelName: string, a: Analysis, channels: number): Check[] {
  const shapeOf = (type: string) => {
    const found = a.blocks.filter((b) => b.type === type);
    return found.length === 1 ? a.shapes.get(found[0].id) : undefined;
  };
  const input = shapeOf("Input"), output = shapeOf("Output");
  const named = [...a.errors].map(([id, message]) => `${a.blocks.find((b) => b.id === id)?.name ?? "Block"}: ${message}`);
  const unsuitable = named.filter((m) => !/connect/i.test(m));
  const checks: Check[] = [
    { label: `Input is one spectrum of ${channels} channels: (${channels}, 1)`, ok: input?.length === 2 && input[0] === channels && input[1] === 1, details: [] },
    { label: "Output is one target value per spectrum: (1,), linear", ok: output?.length === 1 && output[0] === 1, details: output || named.length || a.problems.length ? [] : ["The prediction could not be computed."] },
    { label: "Blocks are connected, without loops", ok: !a.problems.length && !named.some((m) => /connect/i.test(m)), details: [...a.problems, ...named.filter((m) => /connect/i.test(m))] },
    { label: `Every layer works with ${channels} channels`, ok: !a.problems.length && !named.length, details: unsuitable.length || a.ok ? unsuitable : ["Checked once every block is connected."] },
  ];
  const file: Check = { label: "The exported Keras file reproduces the architecture and parameter count", ok: false, details: [] };
  if (a.ok) {
    try {
      const code = generateKerasCode(modelName, a.blocks, a.shapes);
      const again = importPython(code, channels), b = analyse(again.nodes, again.edges, channels);
      file.ok = b.ok && b.total.trainable === a.total.trainable && b.total.frozen === a.total.frozen
        && generateKerasCode(again.name, b.blocks, b.shapes) === code;
      if (!file.ok) file.details.push("The file gives a different network. Please report this design.");
    } catch (error) { file.details.push((error as Error).message); }
  } else file.details.push("Checked once the items above are fixed.");
  return [...checks, file];
}
