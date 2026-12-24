/** One block on the canvas. Adapted from BlockDL's LayerNode.tsx (MPL-2.0). */
import { memo } from "react";
import { Handle, Position, type NodeProps } from "@xyflow/react";
import { labelOf, layerDefinitions, showShape, type Params } from "../lib/layer-definitions";
import { useFlowStore, type BlockNode } from "../lib/flow-store";

function summary(type: string, p: Params): string {
  switch (type) {
    case "Conv1D": case "SeparableConv1D": case "Conv1DTranspose":
      return `${p.filters} filters · k ${p.kernel_size}${Number(p.strides) > 1 ? ` · s ${p.strides}` : ""}${p.activation !== "linear" ? ` · ${p.activation}` : ""}`;
    case "MultiScaleConv1D": return `k ${p.kernel_sizes} · ${p.activation}`;
    case "Dense": return `${p.units} units${p.activation !== "linear" ? ` · ${p.activation}` : ""}`;
    case "Activation": return String(p.activation);
    case "MaxPooling1D": case "AveragePooling1D": return `pool ${p.pool_size} · s ${p.strides || p.pool_size}`;
    case "Dropout": case "SpatialDropout1D": return `rate ${p.rate}`;
    case "LSTM": case "GRU": return `${p.units} units${p.bidirectional ? " · both ways" : ""}`;
    case "MultiHeadAttention": case "TransformerBlock": return `${p.num_heads} heads`;
    case "_TransformerEncoderBlock": return `${p.num_heads} heads · MLP ${p.mlp_dim}`;
    case "_PatchEmbedding1D": return `${p.patch_num} patches · ${p.embed_dim}`;
    case "MarkLayer": return `${Math.round(Number(p.fraction) * 100)}% of wavelengths`;
    case "Concatenate": return Number(p.axis) === 1 ? "along the spectrum" : "channels";
    case "Reshape": return `(${p.target_shape})`;
    default: return "";
  }
}

export const LayerNode = memo(function LayerNode({ id, data, selected }: NodeProps<BlockNode>) {
  const shape = useFlowStore((s) => s.analysis.shapes.get(id));
  const error = useFlowStore((s) => s.analysis.errors.get(id));
  const def = layerDefinitions[data.type];
  return (
    <div className={`block${selected ? " selected" : ""}${error ? " broken" : ""}`} data-category={def.category} title={error ?? data.name}>
      {data.type !== "Input" && <Handle type="target" position={Position.Top} />}
      <strong>{labelOf(data.type)}</strong>
      <span className="block-detail">{summary(data.type, data.params) || data.name}</span>
      <span className="block-shape">{error ? "Needs attention" : shape ? showShape(shape) : "…"}</span>
      {data.type !== "Output" && <Handle type="source" position={Position.Bottom} />}
    </div>
  );
});
