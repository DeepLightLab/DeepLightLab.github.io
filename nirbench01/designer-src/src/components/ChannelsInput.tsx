import { useState } from "react";
import { useFlowStore } from "../lib/flow-store";

/** Number of spectral channels. Keeps half-typed values out of the model. */
export function ChannelsInput({ id }: { id: string }) {
  const { length, setLength } = useFlowStore();
  const [draft, setDraft] = useState<string | null>(null);
  const valid = (text: string) => { const v = Number(text); return Number.isInteger(v) && v > 0 && v <= 20000; };
  // A valid draft that differs from the length is stale: the length was changed elsewhere.
  const shown = draft === null || (valid(draft) && Number(draft) !== length) ? length : draft;
  return (
    <input id={id} type="number" min={1} max={20000} value={shown} onBlur={() => setDraft(null)}
      onChange={(e) => { setDraft(e.target.value); if (valid(e.target.value)) setLength(Number(e.target.value)); }} />
  );
}
