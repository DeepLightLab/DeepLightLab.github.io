/** Validation report shown before a model is downloaded. */
import { useEffect, useMemo, useRef, useState } from "react";
import { CircleCheck, CircleX, Download, TriangleAlert } from "lucide-react";
import { useFlowStore } from "../lib/flow-store";
import { fileStem } from "../lib/code-generation";
import { analyse } from "../lib/dag-parser";
import { siteDatasets } from "../lib/site";
import { validateModel } from "../lib/validate";
import { CopyButton } from "./CopyButton";
import { ChannelsInput } from "./ChannelsInput";

const ALL = "";

/** The command for the benchmark's own launcher. Without --dataset it runs every task. */
function BenchmarkCommand() {
  const { modelName, dataset, length, nodes, edges } = useFlowStore();
  const picked = siteDatasets.find((d) => d.id === dataset && d.features === length);
  const [task, setTask] = useState(picked?.id ?? ALL);
  const targets = task === ALL ? siteDatasets : siteDatasets.filter((d) => d.id === task);
  const lengths = [...new Set(targets.map((d) => d.features))].filter((n) => !analyse(nodes, edges, n).ok);
  const file = `${fileStem(modelName)}.py`;
  const command = `python benchmark_newmodel.py --model-file ${file}${task === ALL ? "" : ` --dataset ${task}`}`;
  return (
    <section className="benchmark" aria-labelledby="benchmark-title">
      <h3 id="benchmark-title">Benchmark it on your computer</h3>
      <p>Copy {file} to models/newmodel/ in the NIRBENCH folder, then run this there:</p>
      <div className="benchmark-task"><label htmlFor="benchmark-task">Run on</label>
        <select id="benchmark-task" value={task} onChange={(e) => setTask(e.target.value)}>
          <option value={ALL}>All {siteDatasets.length} tasks</option>
          {siteDatasets.map((d) => <option key={d.id} value={d.id}>{d.number}. {d.label}, {d.target}</option>)}
        </select></div>
      <div className="command"><code>{command}</code><CopyButton text={command} label="Copy command" /></div>
      {!!lengths.length && <p className="command-problem">This model does not work with {lengths.sort((a, b) => a - b).join(", ")} channels, so {task === ALL ? "some of these tasks" : "this task"} would fail.</p>}
    </section>
  );
}

export function ValidateDialog({ onClose, onDownload }: { onClose: () => void; onDownload: () => void }) {
  const { modelName, analysis, length } = useFlowStore();
  const dialog = useRef<HTMLDialogElement>(null);
  const checks = useMemo(() => validateModel(modelName, analysis, length), [modelName, analysis, length]);
  const failed = checks.filter((c) => !c.ok).length;
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  return (
    <dialog ref={dialog} className="validate" aria-labelledby="validate-title" onClose={onClose}
      onClick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
      <div className="validate-body">
        <h2 id="validate-title">{failed ? "This model is not ready yet" : "The model is valid"}</h2>
        <div className="validate-data">
          <p><TriangleAlert size={16} /><b>Does the input match your spectra?</b></p>
          <div className="validate-channels"><label htmlFor="validate-channels">Spectral channels in your data</label><ChannelsInput id="validate-channels" /></div>
          <table aria-label="Expected layout of your data file">
            <thead><tr><th>channel 1</th><th>channel 2</th><th>…</th><th>channel {length}</th><th className="target">target</th></tr></thead>
            <tbody><tr><td>0.412</td><td>0.415</td><td>…</td><td>0.733</td><td className="target">12.6</td></tr></tbody>
          </table>
          <p>One sample per row, {length + 1} columns: {length} channels, then the target in the last column. The target is not part of the model input.</p>
        </div>
        <ul className="checks">
          {checks.map((c) => (
            <li key={c.label} className={c.ok ? "passed" : "failed"}>
              {c.ok ? <CircleCheck size={17} aria-label="Passed" /> : <CircleX size={17} aria-label="Not passed" />}
              <div>{c.label}{c.details.map((d) => <small key={d}>{d}</small>)}</div>
            </li>
          ))}
        </ul>
        {!failed && !!siteDatasets.length && <BenchmarkCommand />}
        <p className="validate-next">Train and test the model on your own computer. Running the downloaded file with Python repeats these checks in Keras.</p>
        <div className="validate-actions">
          <button type="button" className="tool" onClick={() => dialog.current?.close()}>Keep editing</button>
          <button type="button" className="button primary" disabled={failed > 0} onClick={() => { onDownload(); dialog.current?.close(); }}><Download size={15} />Download .py</button>
        </div>
      </div>
    </dialog>
  );
}
