/** The drawing area. Adapted from BlockDL's CanvasEditor.tsx (MPL-2.0). */
import { useEffect, useRef } from "react";
import { Background, ConnectionLineType, Controls, MiniMap, ReactFlow, useNodesInitialized, useReactFlow, type EdgeTypes, type NodeTypes } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { DeletableEdge } from "./DeletableEdge";
import { LayerNode } from "./LayerNode";
import { useFlowStore } from "../lib/flow-store";
import { NODE_HEIGHT, NODE_WIDTH } from "../lib/layout";

const nodeTypes: NodeTypes = { layerNode: LayerNode as NodeTypes[string] };
const edgeTypes: EdgeTypes = { smoothstep: DeletableEdge };

function useShortcuts() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable) return;
      const s = useFlowStore.getState(), key = e.key.toLowerCase();
      if (e.key === "Delete" || e.key === "Backspace") s.removeSelected();
      else if (!(e.ctrlKey || e.metaKey)) return;
      else if (key === "z") (e.shiftKey ? s.redo : s.undo)();
      else if (key === "y") s.redo();
      else if (key === "c" && !String(getSelection())) s.copy();
      else if (key === "v" && s.clipboard.nodes.length) s.paste();
      else return;
      e.preventDefault();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);
}

export function CanvasEditor() {
  const { nodes, edges, onNodesChange, onEdgesChange, connect, canConnect, addBlock, checkpoint, fitKey } = useFlowStore();
  const flow = useReactFlow();
  const ready = useNodesInitialized();
  const fitted = useRef(-1), canvas = useRef<HTMLDivElement>(null);
  useShortcuts();
  useEffect(() => {
    if (!ready || fitted.current === fitKey) return; // adding a block must not move the view
    fitted.current = fitKey;
    const box = flow.getNodesBounds(flow.getNodes()), pane = canvas.current!;
    if (pane.clientHeight / (box.height * 1.24) >= 0.25) void flow.fitView({ padding: 0.12, maxZoom: 1, duration: 250 });
    else { // a very deep network would be unreadable in one view: start at its first block
      const zoom = 0.55, first = flow.getNodes().reduce((a, b) => (b.position.y < a.position.y ? b : a));
      void flow.setViewport({ x: pane.clientWidth / 2 - (first.position.x + NODE_WIDTH / 2) * zoom, y: 28 - first.position.y * zoom, zoom }, { duration: 250 });
    }
  }, [ready, fitKey, flow]);

  return (
    <div className="canvas" ref={canvas}
      onDragOver={(e) => { if (e.dataTransfer.types.includes("application/x-nirbench-layer")) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } }}
      onDrop={(e) => {
        const type = e.dataTransfer.getData("application/x-nirbench-layer");
        if (!type) return;
        e.preventDefault();
        const p = flow.screenToFlowPosition({ x: e.clientX, y: e.clientY });
        addBlock(type, { x: p.x - NODE_WIDTH / 2, y: p.y - NODE_HEIGHT / 2 });
      }}>
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
        onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} onConnect={connect} isValidConnection={canConnect}
        onNodeDragStart={() => checkpoint()} deleteKeyCode={null} multiSelectionKeyCode={["Control", "Meta", "Shift"]}
        connectionLineType={ConnectionLineType.SmoothStep} connectionRadius={34} minZoom={0.08} maxZoom={1.6}>
        <Background gap={22} size={1.4} color="#d5e0e9" />
        <Controls showInteractive={false} />
        <MiniMap pannable zoomable nodeColor="#9fb9cc" maskColor="rgba(245,247,251,.75)" />
      </ReactFlow>
    </div>
  );
}
