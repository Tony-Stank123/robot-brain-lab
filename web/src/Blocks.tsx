/** The block canvas. A drawing goes in, and every change comes out as a new drawing. */
import {
  addEdge,
  Background,
  Controls,
  Handle,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { createContext, useContext, useEffect, useRef } from "react";
import type { Drawing, Editor } from "./designs";

type Settings = Record<string, number | string>;
type BlockNode = Node<{ kind: string; settings: Settings }, "block">;

const Specs = createContext<{ editor: Editor; wrong: string | null }>(null!);

function Block({ id, data }: NodeProps<BlockNode>) {
  const { editor, wrong } = useContext(Specs);
  const { updateNodeData } = useReactFlow();
  const spec = editor.blocks[data.kind];
  if (!spec) return <div className="block wrong">Doesn't fit this machine</div>;
  const set = (name: string, value: number | string) =>
    updateNodeData(id, { settings: { ...data.settings, [name]: value } });
  const kind = data.kind === "sense" ? "feels" : spec.output ? "thinks" : "moves";
  return (
    <div className={`block ${kind}${wrong === id ? " wrong" : ""}`}>
      <b title={spec.help}>{spec.label}</b>
      {spec.ports.map(([port, label]) => (
        <div className="port" key={port}>
          <Handle type="target" position={Position.Left} id={port} />
          {label}
        </div>
      ))}
      {spec.settings.map((s) => {
        const value = data.settings[s.name] ?? s.default;
        if (s.choices)
          return (
            <select
              key={s.name}
              className="nodrag"
              aria-label={`${s.label}, ${spec.label}`}
              value={String(value)}
              onChange={(e) => set(s.name, e.target.value)}
            >
              <option value="">Choose one</option>
              {(s.choices === "senses"
                ? Object.entries(editor.senses).map(([k, v]) => [k, v.label] as const)
                : editor.motors.map((m) => [m, m] as const)
              ).map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>
          );
        return (
          <label key={s.name}>
            {s.label}
            <input
              className="nodrag"
              type="number"
              step={0.1}
              min={s.low}
              max={s.high}
              defaultValue={Number(value)}
              onChange={(e) => Number.isFinite(e.target.valueAsNumber) && set(s.name, e.target.valueAsNumber)}
            />
          </label>
        );
      })}
      {spec.output && <Handle type="source" position={Position.Right} />}
    </div>
  );
}

const TYPES = { block: Block };

interface Props {
  editor: Editor;
  drawing: Drawing;
  wrong: string | null; // id of a block with a problem
  onChange: (drawing: Drawing) => void;
}

function Canvas({ editor, drawing, onChange }: Props) {
  const flow = useReactFlow();
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Buttons that appear below make the canvas smaller, so bring everything back into view
    const watcher = new ResizeObserver(() => void flow.fitView({ maxZoom: 1, padding: 0.15 }));
    watcher.observe(box.current!);
    return () => watcher.disconnect();
  }, [flow]);
  const [nodes, setNodes, onNodesChange] = useNodesState<BlockNode>(
    drawing.nodes.map((n) => ({
      id: n.id,
      type: "block",
      position: { x: n.x ?? 0, y: n.y ?? 0 },
      data: { kind: n.kind, settings: n.settings ?? {} },
    })),
  );
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(
    drawing.links.map((l) => ({
      id: `${l.from}>${l.to}.${l.port}`,
      source: l.from,
      target: l.to,
      targetHandle: l.port,
    })),
  );

  const said = useRef("");
  useEffect(() => {
    const next: Drawing = {
      nodes: nodes.map((n) => ({
        id: n.id,
        ...n.data,
        x: Math.round(n.position.x),
        y: Math.round(n.position.y),
      })),
      links: edges.map((e) => ({ from: e.source, to: e.target, port: e.targetHandle! })),
    };
    const text = JSON.stringify(next);
    if (said.current && said.current !== text) onChange(next);
    said.current = text;
  }, [nodes, edges, onChange]);

  const add = (kind: string) => {
    const spec = editor.blocks[kind]!;
    const taken = new Set(nodes.map((n) => n.id));
    let i = nodes.length + 1;
    while (taken.has(`b${i}`)) i++;
    const { width, height } = box.current!.getBoundingClientRect();
    const { left, top } = box.current!.getBoundingClientRect();
    const wobble = (nodes.length % 5) * 24;
    const position = flow.screenToFlowPosition({ x: left + width / 2 - 90 + wobble, y: top + height / 3 + wobble });
    const settings = Object.fromEntries(
      spec.settings.map((s) => [
        s.name,
        s.choices === "senses"
          ? Object.keys(editor.senses)[0]!
          : s.choices === "motors"
            ? editor.motors[0]!
            : s.default,
      ]),
    );
    setNodes((all) => [
      ...all.map((n) => ({ ...n, selected: false })),
      { id: `b${i}`, type: "block", position, data: { kind, settings }, selected: true },
    ]);
  };

  return (
    <>
      <div className="chips" role="toolbar" aria-label="Add a block">
        {Object.entries(editor.blocks).map(([k, b]) => (
          <button key={k} title={b.help} onClick={() => add(k)}>
            {b.label}
          </button>
        ))}
      </div>
      <div className="canvas" ref={box}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={TYPES}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={(c) =>
            setEdges((all) => addEdge({ ...c, id: `${c.source}>${c.target}.${c.targetHandle}` }, all))
          }
          deleteKeyCode={["Delete", "Backspace"]}
          minZoom={0.3}
          fitView
          fitViewOptions={{ maxZoom: 1, padding: 0.15 }}
        >
          <Background gap={20} color="#2f6b5d" />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <p className="soft">
        Drag from a dot on the right of one block to a dot on the left of another. Press Delete to remove what you
        selected.
      </p>
    </>
  );
}

export default function Blocks(props: Props) {
  return (
    <Specs.Provider value={{ editor: props.editor, wrong: props.wrong }}>
      <ReactFlowProvider>
        <Canvas {...props} />
      </ReactFlowProvider>
    </Specs.Provider>
  );
}
