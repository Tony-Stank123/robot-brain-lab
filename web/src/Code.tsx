/** The editor for Python and settings. Its colours come from the page's own theme. */
import { python } from "@codemirror/lang-python";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { EditorView } from "@codemirror/view";
import { tags } from "@lezer/highlight";
import CodeMirror from "@uiw/react-codemirror";

interface Props {
  text: string;
  label: string;
  language?: "python" | "json";
  onChange?: (text: string) => void; // without it, the text can only be read
}

const look = [
  EditorView.theme({
    "&": { backgroundColor: "transparent", color: "var(--text)", fontSize: "13px", height: "100%" },
    "&.cm-focused": { outline: "none" },
    ".cm-scroller": { fontFamily: '"Cascadia Code", "Cascadia Mono", Consolas, ui-monospace, monospace', lineHeight: "1.55" },
    ".cm-content": { padding: "10px 0", caretColor: "var(--accent)" },
    ".cm-gutters": { backgroundColor: "transparent", color: "var(--faint)", border: "0", paddingLeft: "4px" },
    ".cm-activeLine, .cm-activeLineGutter": { backgroundColor: "var(--line)" },
    ".cm-activeLineGutter": { color: "var(--text)" },
    ".cm-cursor": { borderLeftColor: "var(--accent)" },
    "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, .cm-content ::selection": {
      backgroundColor: "color-mix(in srgb, var(--accent-fill) 38%, transparent) !important",
      color: "inherit",
    },
    ".cm-matchingBracket": { backgroundColor: "var(--accent-wash) !important", outline: "0" },
    ".cm-tooltip": { backgroundColor: "var(--panel)", border: "0", borderRadius: "8px", boxShadow: "var(--float)" },
    ".cm-tooltip-autocomplete ul li[aria-selected]": { backgroundColor: "var(--hover)", color: "var(--text)" },
  }),
  syntaxHighlighting(
    HighlightStyle.define([
      { tag: [tags.keyword, tags.operatorKeyword, tags.moduleKeyword, tags.controlKeyword], color: "var(--code-key)" },
      { tag: [tags.string, tags.special(tags.string)], color: "var(--code-string)" },
      { tag: [tags.number, tags.bool, tags.null], color: "var(--code-number)" },
      { tag: [tags.comment, tags.lineComment], color: "var(--code-comment)" },
      { tag: [tags.function(tags.definition(tags.variableName)), tags.definition(tags.className)], fontWeight: "600" },
      { tag: tags.propertyName, color: "var(--code-name)" },
    ]),
  ),
];
const WRAP = [EditorView.lineWrapping];

export default function Code({ text, label, language = "python", onChange }: Props) {
  return (
    <CodeMirror
      className="code"
      value={text}
      theme="none"
      aria-label={label}
      extensions={language === "python" ? [python(), ...look] : [...look, ...WRAP]}
      editable={!!onChange}
      onChange={onChange}
      data-own-keys
      basicSetup={{ foldGutter: false, highlightActiveLine: !!onChange, highlightActiveLineGutter: !!onChange, syntaxHighlighting: false }}
    />
  );
}
