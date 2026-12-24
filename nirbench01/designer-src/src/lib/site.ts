/** Data the NIRBENCH site already publishes in ../data.js. */
export interface SiteModel { id: string; name: string; family: string; subtitle: string; codeHref: string }
export interface SiteDataset { id: string; number: number; label: string; target: string; features: number }
declare global { interface Window { NIRBENCH_DATA?: { models: SiteModel[]; datasets: SiteDataset[] } } }

/** Every model that offers a Keras .py in assets/. New ones appear by themselves. */
export const siteModels: SiteModel[] = (window.NIRBENCH_DATA?.models ?? [])
  .filter((m) => /^assets\/.+\.py$/.test(m.codeHref) && !["Foundation", "Classical"].includes(m.family));
export const siteDatasets: SiteDataset[] = window.NIRBENCH_DATA?.datasets ?? [];

export async function fetchModel(m: SiteModel): Promise<string> {
  if (location.protocol === "file:")
    throw new Error("Browsers block reading model files when the page is opened from disk. Run serve.py and use its address, or use Open .py.");
  const response = await fetch(`../${m.codeHref}`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${m.codeHref} could not be read (${response.status}).`);
  return response.text();
}

/** From assets/mean_spectra, written by scripts/make_mean_spectra.py. */
export interface MeanSpectrum { wavelengths: number[]; values: number[] }
const spectra = new Map<string, Promise<MeanSpectrum>>();

export function fetchMeanSpectrum(id: string): Promise<MeanSpectrum> {
  if (!spectra.has(id)) {
    const load = async () => {
      if (location.protocol === "file:") throw new Error("The mean spectrum needs the page to be opened from a web server, such as serve.py.");
      const response = await fetch(`../assets/mean_spectra/${encodeURIComponent(id)}.csv`);
      if (!response.ok) throw new Error(`The mean spectrum could not be read (${response.status}).`);
      const rows = (await response.text()).trim().split(/\r?\n/).slice(1).map((line) => line.split(",").map(Number));
      if (!rows.length || rows.some((r) => r.length !== 2 || !r.every(Number.isFinite))) throw new Error("The mean spectrum file is not valid.");
      return { wavelengths: rows.map((r) => r[0]), values: rows.map((r) => r[1]) };
    };
    const result = load();
    result.catch(() => spectra.delete(id)); // allow another try
    spectra.set(id, result);
  }
  return spectra.get(id)!;
}
