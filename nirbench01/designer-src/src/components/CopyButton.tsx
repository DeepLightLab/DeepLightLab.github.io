import { useState } from "react";
import { Check, Copy } from "lucide-react";

export function CopyButton({ text, label = "Copy", className = "" }: { text: string; label?: string; className?: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try { await navigator.clipboard.writeText(text); setCopied(true); setTimeout(() => setCopied(false), 2000); } catch { /* blocked: the text can still be selected */ }
  };
  return <button type="button" className={`tool ${className}`} onClick={copy}>{copied ? <Check size={14} /> : <Copy size={14} />}{copied ? "Copied" : label}</button>;
}
