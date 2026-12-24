/** Live Keras code. Adapted from BlockDL's CodeViewer.tsx (MPL-2.0). */
import CodeMirror, { EditorView } from "@uiw/react-codemirror";
import { python } from "@codemirror/lang-python";
import { CopyButton } from "./CopyButton";

const extensions = [python(), EditorView.contentAttributes.of({ "aria-label": "Generated Keras code" })];

export function CodeViewer({ code }: { code: string }) {
  if (!code) return <p className="code-empty">The code appears when every block is connected and valid. The Settings tab lists what is missing.</p>;
  return (
    <div className="code">
      <CopyButton text={code} className="code-copy" />
      <CodeMirror value={code} height="100%" extensions={extensions} editable={false} basicSetup={{ highlightActiveLine: false, highlightActiveLineGutter: false }} />
    </div>
  );
}
