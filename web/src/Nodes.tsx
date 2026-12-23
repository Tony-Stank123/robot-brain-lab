/** The node editor. A drawing goes in, and every change comes out as a new drawing. */
import {
  addEdge,
  Background,
  BackgroundVariant,
  Handle,
  Panel,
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
import "@xyflow/react/dist/base.css";
import { createContext, useContext, useEffect, useRef } from "react";
import type { Drawing, Editor } from "./designs";
import { Icon } from "./icons";
import { IconButton } from "./ui";

type Settings = Record<string, number | string>;
type BrainNode = Node<{ kind: string; settings: Settings }, "node">;

const Specs = createContext<{ editor: Editor; wrong: string | null }>(null!);
const DRAG = "application/x-robot-node";

/** Which part of the brain a node belongs to. */
const roleOf = (editor: Editor, kind: string) =>
  kind === "sense" ? "feel" : editor.blocks[kind]?.output === false ? "move" : "think";
const ROLES = {
  feel: ["Feel", "eye"],
  think: ["Think", "flash"],
  move: ["Move", "bot"],
} as const;

function NodeBox({ id, data, selected }: NodeProps<BrainNode>) {
  const { editor, wrong } = useContext(Specs);
  const { updateNodeData } = useReactFlow();
  const spec = editor.blocks[data.kind];
  if (!spec) return <div className="node wrong">Doesn't fit this machine</div>;
  const set = (name: string, value: number | string) =>
    updateNodeData(id, { settings: { ...data.settings, [name]: value } });
  return (
    <div className={`node${wrong === id ? " wrong" : ""}${selected ? " selected" : ""}`}>
      <header data-tip={spec.help}>
        <Icon name={ROLES[roleOf(editor, data.kind)][1]} size={16} />
        <b>{spec.label}</b>
        {spec.output && <Handle type="source" position={Position.Right} />}
      </header>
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
              className="nodrag nowheel input"
              aria-label={`${s.label}, ${spec.label}`}
              value={String(value)}
              onChange={(e) => set(s.name, e.target.value)}
            >
              <button type="button">
                <span className="selected">
                  {s.choices === "senses" ? (editor.senses[String(value)]?.label ?? "Choose one") : String(value) || "Choose one"}
                </span>
              </button>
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
          <label key={s.name} className="setting-row">
            {s.label}
            <input
              className="nodrag input"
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
    </div>
  );
}

const TYPES = { node: NodeBox };

interface Props {
  editor: Editor;
  drawing: Drawing;
  wrong: string | null; // id of a node with a problem
  onChange: (drawing: Drawing) => void;
}

function Canvas({ editor, drawing, onChange }: Props) {
  const flow = useReactFlow();
  const box = useRef<HTMLDivElement>(null);
  const fit = () => void flow.fitView({ maxZoom: 1, padding: 0.14 });
  useEffect(() => {
    // The window can change size, so bring everything back into view
    const watcher = new ResizeObserver(fit);
    watcher.observe(box.current!);
    return () => watcher.disconnect();
  }, [flow]);
  const [nodes, setNodes, onNodesChange] = useNodesState<BrainNode>(
    drawing.nodes.map((n) => ({
      id: n.id,
      type: "node",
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

  const add = (kind: string, at?: { x: number; y: number }) => {
    const spec = editor.blocks[kind];
    if (!spec) return;
    const taken = new Set(nodes.map((n) => n.id));
    let i = nodes.length + 1;
    while (taken.has(`b${i}`)) i++;
    const { left, top, width, height } = box.current!.getBoundingClientRect();
    const wobble = (nodes.length % 5) * 24;
    const spot = at ?? { x: left + width / 2 - 90 + wobble, y: top + height / 3 + wobble };
    const settings = Object.fromEntries(
      spec.settings.map((s) => [
        s.name,
        s.choices === "senses" ? Object.keys(editor.senses)[0]! : s.choices === "motors" ? editor.motors[0]! : s.default,
      ]),
    );
    setNodes((all) => [
      ...all.map((n) => ({ ...n, selected: false })),
      { id: `b${i}`, type: "node", position: flow.screenToFlowPosition(spot), data: { kind, settings }, selected: true },
    ]);
  };
  const kinds = Object.entries(editor.blocks);

  return (
    <div className="graph" data-own-keys>
      <div className="palette scrolls" role="toolbar" aria-label="Add a node" aria-orientation="vertical">
        {(Object.keys(ROLES) as (keyof typeof ROLES)[]).map((role) => (
          <div key={role}>
            <h3>{ROLES[role][0]}</h3>
            {kinds
              .filter(([k]) => roleOf(editor, k) === role)
              .map(([k, b]) => (
                <button
                  key={k}
                  type="button"
                  data-tip={b.help}
                  draggable
                  onDragStart={(e) => e.dataTransfer.setData(DRAG, k)}
                  onClick={() => add(k)}
                >
                  <Icon name={ROLES[role][1]} size={16} />
                  {b.label}
                </button>
              ))}
          </div>
        ))}
      </div>
      <div
        className="canvas"
        ref={box}
        onDragOver={(e) => e.dataTransfer.types.includes(DRAG) && e.preventDefault()}
        onDrop={(e) => add(e.dataTransfer.getData(DRAG), { x: e.clientX - 90, y: e.clientY - 18 })}
      >
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={TYPES}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={(c) =>
            // An input takes one signal, so a new link replaces the old one
            setEdges((all) =>
              addEdge(
                { ...c, id: `${c.source}>${c.target}.${c.targetHandle}` },
                all.filter((e) => e.target !== c.target || e.targetHandle !== c.targetHandle),
              ),
            )
          }
          deleteKeyCode={["Delete", "Backspace"]}
          minZoom={0.3}
          maxZoom={1.6}
          fitView
          fitViewOptions={{ maxZoom: 1, padding: 0.14 }}
          attributionPosition="bottom-center"
        >
          <Background variant={BackgroundVariant.Dots} gap={20} size={1.4} color="var(--dots)" />
          <Panel position="bottom-left" className="zoom">
            <IconButton icon="subtract" label="Zoom out" onClick={() => void flow.zoomOut({ duration: 150 })} />
            <IconButton icon="add" label="Zoom in" onClick={() => void flow.zoomIn({ duration: 150 })} />
            <IconButton icon="zoom_fit" label="Show everything" onClick={() => void flow.fitView({ maxZoom: 1, padding: 0.14, duration: 200 })} />
          </Panel>
        </ReactFlow>
      </div>
    </div>
  );
}

export default function Nodes(props: Props) {
  return (
    <Specs.Provider value={{ editor: props.editor, wrong: props.wrong }}>
      <ReactFlowProvider>
        <Canvas {...props} />
      </ReactFlowProvider>
    </Specs.Provider>
  );
}
