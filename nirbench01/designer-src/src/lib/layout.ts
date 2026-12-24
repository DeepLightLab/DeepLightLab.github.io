/** Tidy top-to-bottom placement of the blocks. */
import dagre from "@dagrejs/dagre";

export const NODE_WIDTH = 196;
export const NODE_HEIGHT = 78;

export function arrange<N extends { id: string }>(nodes: N[], edges: { source: string; target: string }[]): (N & { position: { x: number; y: number } })[] {
  const g = new dagre.graphlib.Graph();
  g.setGraph({ rankdir: "TB", ranksep: 38, nodesep: 34, edgesep: 18 });
  g.setDefaultEdgeLabel(() => ({}));
  nodes.forEach((n) => g.setNode(n.id, { width: NODE_WIDTH, height: NODE_HEIGHT }));
  edges.forEach((e) => g.setEdge(e.source, e.target));
  dagre.layout(g);
  return nodes.map((n) => {
    const { x, y } = g.node(n.id);
    return { ...n, position: { x: Math.round(x - NODE_WIDTH / 2), y: Math.round(y - NODE_HEIGHT / 2) } };
  });
}
