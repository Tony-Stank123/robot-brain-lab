/** The Python editor. */
import { python } from "@codemirror/lang-python";
import CodeMirror from "@uiw/react-codemirror";

interface Props {
  text: string;
  label: string;
  onChange?: (text: string) => void; // without it, the text can only be read
}

export default function Code({ text, label, onChange }: Props) {
  return (
    <CodeMirror
      className="code"
      value={text}
      theme="dark"
      aria-label={label}
      extensions={[python()]}
      editable={!!onChange}
      onChange={onChange}
      basicSetup={{ foldGutter: false, highlightActiveLine: !!onChange }}
    />
  );
}
