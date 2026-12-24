"""Copy the benchmark's custom Keras layers out of the site's model files.

Usage: python scripts/extract_custom_layers.py <website folder>
Writes src/lib/custom-sources.json. Run it again when a custom layer changes.
"""
import ast
import json
import sys
from pathlib import Path

WANTED = {
    "ParametricGELU": "SpectraNet32.py",
    "SpectralUNetSoftplus": "SpectralUNet.py",
    "SpectralUNetNearestResize1D": "SpectralUNet.py",
    "TransformerBlock": "Spectraformer.py",
    "_PatchEmbedding1D": "SpectraTr.py",
    "_TransformerEncoderBlock": "SpectraTr.py",
    "ClsPool": "SpectraTr.py",
    "MarkLayer": "MarkSpectra.py",
}


def segment(text, node):
    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
    return "\n".join(text.splitlines()[first - 1 : node.end_lineno])


def main():
    assets = Path(sys.argv[1]) / "assets"
    out = {}
    for name, filename in WANTED.items():
        text = (assets / filename).read_text(encoding="utf-8")
        nodes = {n.name: n for n in ast.parse(text).body
                 if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        used = {n.id for n in ast.walk(nodes[name]) if isinstance(n, ast.Name)}
        helpers = {h: segment(text, n) for h, n in nodes.items()
                   if isinstance(n, ast.FunctionDef) and h in used}
        out[name] = {"file": filename, "helpers": helpers, "source": segment(text, nodes[name])}
    target = Path(__file__).resolve().parents[1] / "src/lib/custom-sources.json"
    target.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(out)} layers -> {target}")


if __name__ == "__main__":
    main()
