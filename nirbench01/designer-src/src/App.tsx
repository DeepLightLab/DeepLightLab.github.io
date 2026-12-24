import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ReactFlowProvider } from "@xyflow/react";
import { CircleCheck, FilePlus2, FolderOpen, Network, Redo2, TriangleAlert, Undo2, X } from "lucide-react";
import { BlockPalette } from "./components/BlockPalette";
import { CanvasEditor } from "./components/CanvasEditor";
import { ChannelsInput } from "./components/ChannelsInput";
import { CodeViewer } from "./components/CodeViewer";
import { Inspector } from "./components/Inspector";
import { ValidateDialog } from "./components/ValidateDialog";
import { fileStem, generateKerasCode } from "./lib/code-generation";
import { useFlowStore } from "./lib/flow-store";
import { fetchModel, siteDatasets, siteModels, type SiteModel } from "./lib/site";

function LengthControl() {
  const { length, dataset, setLength } = useFlowStore();
  const chosen = siteDatasets.find((d) => d.id === dataset && d.features === length);
  return (
    <div className="length">
      <label htmlFor="length">Spectral channels</label>
      <ChannelsInput id="length" />
      {!!siteDatasets.length && (
        <select aria-label="Use the length of a benchmark dataset" value={chosen?.id ?? ""} onChange={(e) => { const d = siteDatasets.find((x) => x.id === e.target.value); if (d) setLength(d.features, d.id); }}>
          <option value="" disabled>Dataset…</option>
          {siteDatasets.map((d) => <option key={d.id} value={d.id}>{d.number}. {d.label}, {d.target} ({d.features})</option>)}
        </select>
      )}
    </div>
  );
}

export default function App() {
  const { modelName, setModelName, analysis, length, past, future, undo, redo, tidy, blank, open, notes, error, dismiss, setError } = useFlowStore();
  const [panel, setPanel] = useState<"settings" | "code">("settings");
  const [busy, setBusy] = useState("");
  const [over, setOver] = useState(false);
  const [validating, setValidating] = useState(false);
  const picker = useRef<HTMLInputElement>(null);

  const code = useMemo(() => (analysis.ok ? generateKerasCode(modelName, analysis.blocks, analysis.shapes) : ""), [analysis, modelName]);
  const problemCount = analysis.problems.length + analysis.errors.size;

  const openModel = useCallback(async (m: SiteModel) => {
    setBusy(m.id);
    try { open(await fetchModel(m)); } catch (e) { setError((e as Error).message); }
    setBusy("");
  }, [open, setError]);

  // designer/?model=DeepSpectra, used by the model cards
  const started = useRef(false);
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const id = new URLSearchParams(location.search).get("model");
    if (!id) return;
    const m = siteModels.find((x) => x.id === id);
    if (m) void openModel(m); else setError(`There is no benchmark model named "${id}".`);
    history.replaceState(null, "", location.pathname); // a reload keeps later edits
  }, [openModel, setError]);

  const openFile = async (file?: File) => {
    if (!file) return;
    if (!/\.py$/i.test(file.name)) { setError("Choose a Python model file (.py)."); return; }
    if (file.size > 2e6) { setError("This file is too large to be a model definition."); return; }
    open(await file.text());
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob([code], { type: "text/x-python;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url; a.download = `${fileStem(modelName)}.py`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className={`designer${over ? " file-over" : ""}`}
      onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); setOver(true); } }}
      onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as globalThis.Node | null)) setOver(false); }}
      onDrop={(e) => { setOver(false); if (e.dataTransfer.files.length) { e.preventDefault(); void openFile(e.dataTransfer.files[0]); } }}>
      <div className="toolbar">
        <div className="model-name"><label htmlFor="model-name">Model name</label>
          <input id="model-name" type="text" value={modelName} spellCheck={false} onChange={(e) => setModelName(e.target.value)} /></div>
        <LengthControl />
        <div className="tools">
          <button type="button" className="tool" onClick={blank}><FilePlus2 size={15} />New</button>
          <button type="button" className="tool" onClick={() => picker.current?.click()}><FolderOpen size={15} />Open .py</button>
          <input ref={picker} type="file" accept=".py" hidden onChange={(e) => { void openFile(e.target.files?.[0]); e.target.value = ""; }} />
          <button type="button" className="tool icon" onClick={undo} disabled={!past.length} aria-label="Undo" title="Undo (Ctrl+Z)"><Undo2 size={15} /></button>
          <button type="button" className="tool icon" onClick={redo} disabled={!future.length} aria-label="Redo" title="Redo (Ctrl+Shift+Z)"><Redo2 size={15} /></button>
          <button type="button" className="tool" onClick={tidy}><Network size={15} />Tidy</button>
        </div>
        <button type="button" className="button primary download" onClick={() => setValidating(true)}><CircleCheck size={15} />Validate and download</button>
      </div>
      <div className="data-warning" role="note">
        <TriangleAlert size={17} />
        <p><b>Set the model input to your own spectra.</b> Spectral channels must equal the number of channels in your data (now {length}). Your data should have one sample per row: the n spectral channels, then the target response in the last column. Do not count the target as a channel.</p>
      </div>
      {(error || notes.length > 0) && (
        <div className={`message${error ? " failed" : ""}`} role={error ? "alert" : "status"}>
          <div>{error ? <p><b>The model could not be opened.</b> {error}</p> : notes.map((x) => <p key={x}>{x}</p>)}</div>
          <button type="button" aria-label="Dismiss" onClick={dismiss}><X size={16} /></button>
        </div>
      )}
      <div className="workspace">
        <BlockPalette onOpenModel={openModel} busy={busy} />
        <ReactFlowProvider><CanvasEditor /></ReactFlowProvider>
        <aside className="side" aria-label="Settings and code">
          <div className="panel-tabs" role="tablist" aria-label="Side panel">
            <button type="button" role="tab" aria-selected={panel === "settings"} onClick={() => setPanel("settings")}>Settings{problemCount ? <i className="count">{problemCount}</i> : null}</button>
            <button type="button" role="tab" aria-selected={panel === "code"} onClick={() => setPanel("code")}>Keras code</button>
          </div>
          {panel === "settings" ? <Inspector /> : <CodeViewer code={code} />}
        </aside>
      </div>
      {validating && <ValidateDialog onClose={() => setValidating(false)} onDownload={download} />}
    </div>
  );
}
