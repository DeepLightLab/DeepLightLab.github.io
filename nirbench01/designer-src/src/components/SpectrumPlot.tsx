/** Mean spectrum of the chosen dataset, with the channels that a block sees. */
import { useEffect, useState } from "react";
import { fieldSize, wholeSpan, type Field } from "../lib/receptive-field";
import { fetchMeanSpectrum, siteDatasets, type MeanSpectrum } from "../lib/site";
import { useFlowStore } from "../lib/flow-store";

export interface Band { label: string; field: Field; vector: boolean }

const [W, H, LEFT, RIGHT, TOP, BOTTOM] = [300, 128, 6, 6, 8, 24];
const show = (x: number) => x.toLocaleString("en-GB", { maximumFractionDigits: 1, useGrouping: false });

function useSpectrum(id: string) {
  const [state, setState] = useState<{ id: string; data?: MeanSpectrum; error?: string }>({ id: "" });
  useEffect(() => {
    if (!id) return;
    let live = true;
    fetchMeanSpectrum(id).then((data) => live && setState({ id, data }), (e: Error) => live && setState({ id, error: e.message }));
    return () => { live = false; };
  }, [id]);
  return state.id === id ? state : { id };
}

/** Round tick values inside from..to. */
function ticks(from: number, to: number): number[] {
  const raw = (to - from) / 4, unit = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map((m) => m * unit).find((s) => s >= raw)!;
  const out = [];
  for (let t = Math.ceil(from / step) * step; t <= to; t += step) out.push(t);
  return out;
}

export function SpectrumPlot({ bands, marked }: { bands: Band[]; marked: boolean }) {
  const { dataset: id, length } = useFlowStore();
  const dataset = siteDatasets.find((d) => d.id === id && d.features === length);
  const { data, error } = useSpectrum(dataset?.id ?? "");
  const [place, setPlace] = useState(0.5);
  const spectrum = data?.values.length === length ? data : undefined;
  const at = (channel: number) => (spectrum ? spectrum.wavelengths[channel] : channel + 1);

  const start = at(0), end = at(length - 1), wide = Math.max(end - start, 1e-9);
  const x = (v: number) => LEFT + ((v - start) / wide) * (W - LEFT - RIGHT);
  const low = spectrum ? Math.min(...spectrum.values) : 0, high = spectrum ? Math.max(...spectrum.values) : 1;
  const y = (v: number) => TOP + (1 - (v - low) / (high - low || 1)) * (H - TOP - BOTTOM);

  if (!dataset && !bands.length) return <p className="muted">Choose a dataset above to see its mean spectrum.</p>;

  const rows = bands[0]?.vector ? 1 : bands[0]?.field.lo.length ?? 0;
  const row = Math.round(place * (rows - 1));
  const spans = bands.map((b) => ({ ...b, ...(b.vector ? wholeSpan(b.field) : { lo: b.field.lo[row], hi: b.field.hi[row] }) }));
  const edge = (channel: number, side: -1 | 1) => { const other = channel + side; return other < 0 || other >= length ? x(at(channel)) : (x(at(channel)) + x(at(other))) / 2; };

  return (
    <figure className="spectrum">
      <figcaption>{dataset ? <><b>Mean spectrum</b> {dataset.number}. {dataset.label}, {dataset.target}</> : <><b>Spectral axis</b> Choose a dataset above to see its mean spectrum.</>}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${dataset ? `Mean spectrum of ${dataset.label}` : "Spectral channels"}${spans.length ? `, with the channels that the selected block sees` : ""}`}>
        {[...spans].reverse().map((s) => s.lo <= s.hi && <rect key={s.label} className="seen" x={edge(s.lo, -1)} y={TOP - 4} width={Math.max(edge(s.hi, 1) - edge(s.lo, -1), 1.5)} height={H - TOP - BOTTOM + 8} />)}
        <line className="axis" x1={LEFT} x2={W - RIGHT} y1={H - BOTTOM + 4} y2={H - BOTTOM + 4} />
        {length > 1 && ticks(start, end).map((t) => <g key={t}><line className="axis" x1={x(t)} x2={x(t)} y1={H - BOTTOM + 4} y2={H - BOTTOM + 8} /><text x={x(t)} y={H - 5} textAnchor={x(t) > W - 24 ? "end" : x(t) < 24 ? "start" : "middle"}>{show(t)}</text></g>)}
        {spectrum && <polyline points={spectrum.values.map((v, i) => `${x(spectrum.wavelengths[i]).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} />}
      </svg>
      <small className="unit">{spectrum ? "Wavelength (nm)" : "Channel number"}</small>
      {error && <p className="muted">{error}</p>}
      {spans.map((s) => s.lo <= s.hi && (
        <p className="seen-range" key={s.label}><b>{s.label}{s.hi - s.lo + 1} {s.hi === s.lo ? "channel" : "channels"}</b> {s.lo + 1} to {s.hi + 1}{spectrum && `, ${show(at(s.lo))} to ${show(at(s.hi))} nm`}</p>
      ))}
      {rows > 1 && bands.some((b) => fieldSize(b.field) < length) && (
        <label className="place">Position along the spectrum
          <input type="range" min={0} max={rows - 1} value={row} onChange={(e) => setPlace(Number(e.target.value) / (rows - 1))} /></label>
      )}
      {!!spans.length && marked && <p className="muted">Based on the evenly spaced placeholder of the Mark layer. Wavelengths chosen from your data give another range.</p>}
    </figure>
  );
}
