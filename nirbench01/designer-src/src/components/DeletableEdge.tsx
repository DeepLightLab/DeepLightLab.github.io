/** Connection with a remove button. Adapted from BlockDL's DeletableEdge.tsx (MPL-2.0). */
import { useState } from "react";
import { BaseEdge, EdgeLabelRenderer, getSmoothStepPath, useReactFlow, type EdgeProps } from "@xyflow/react";
import { X } from "lucide-react";

export function DeletableEdge(props: EdgeProps) {
  const { deleteElements } = useReactFlow();
  const [hovered, setHovered] = useState(false);
  const [path, x, y] = getSmoothStepPath(props);
  const active = hovered || props.selected;
  return (
    <g onMouseEnter={() => setHovered(true)} onMouseLeave={() => setHovered(false)}>
      <BaseEdge path={path} interactionWidth={18} className={active ? "edge-active" : undefined} />
      {active && (
        <EdgeLabelRenderer>
          <button type="button" className="edge-remove nodrag nopan" aria-label="Remove connection" onMouseEnter={() => setHovered(true)} onMouseLeave={() => setHovered(false)}
            style={{ transform: `translate(-50%, -50%) translate(${x}px, ${y}px)` }} onClick={() => deleteElements({ edges: [{ id: props.id }] })}>
            <X size={12} />
          </button>
        </EdgeLabelRenderer>
      )}
    </g>
  );
}
