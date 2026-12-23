/** The 3D view: a robot in a studio. Draws the poses it is given and knows no physics. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { objectPlaces, type FrameBuffer } from "./frames";
import { seconds } from "./live";
import { arc, type Place } from "./motion";
import { drawing } from "./pace";
import type { Telemetry } from "./telemetry";

interface Part {
  body: number;
  kind: string;
  object: boolean;
  movable: boolean;
  shape: "mesh" | "box" | "sphere" | "cylinder" | "capsule" | "ellipsoid";
  mesh: number;
  size: [number, number, number]; // half sizes, or radius and half length
  colour: [number, number, number];
  alpha: number;
  pos: [number, number, number];
  quat: [number, number, number, number]; // w, x, y, z
}

/** The flag is moved like the objects, which are numbered from 0. */
export const FLAG = -1;
const REACH = 0.4; // metres from the flag that count as being there

/** Who gets to know when someone takes hold of an object in the view. */
export interface Hands {
  pick: (object: number | null) => void;
  move: (object: number, to: Place) => void;
}

export interface Scene {
  version: number;
  lanes: number;
  lane_gap: number;
  robot: { id: string; name: string; kind: string; licence: string; citation: string; height: number; reach: number; tall: number };
  bodies: string[];
  feet: string[];
  parts: Part[];
  flag: [number, number, number] | null; // where its foot stands
}

export type Side = "corner" | "road" | "front" | "side" | "top";
export interface Layers {
  motion: boolean; // arrows for the asked and the actual movement
  trail: boolean;
  grid: boolean;
}

const DOG: Record<string, Role> = { trunk: "body", hip: "accent", thigh: "body", calf: "dark" };
type Role = "body" | "dark" | "accent";
const DOG_REACH = 0.43; // metres from its middle to its feet
const FLOOR_METRES = 80;
const LABELS = 13; // distance labels, moved along with the robot
const LABEL_FONT = "500 64px 'Mona Sans Variable', sans-serif";

const css = (name: string) =>
  new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#808080");

const FLOOR = {
  vertexShader: `
    varying vec2 at;
    void main() {
      vec4 place = modelMatrix * vec4(position, 1.0);
      at = place.xy;
      gl_Position = projectionMatrix * viewMatrix * place;
    }`,
  fragmentShader: `
    uniform vec3 floorColour, farColour, lineColour;
    uniform vec2 middle;
    uniform float reach, lines;
    varying vec2 at;
    // 1 on a line of a grid with squares of this size, and 0 beside it. Never thinner than a pixel.
    float grid(float size, float width) {
      vec2 p = at / size;
      vec2 far = abs(fract(p - 0.5) - 0.5) / fwidth(p);
      return clamp(width - min(far.x, far.y), 0.0, 1.0);
    }
    void main() {
      float d = distance(at, middle);
      vec3 colour = mix(farColour, floorColour, exp(-d * d / (reach * reach)));
      float small = grid(0.1, 1.0) * 0.06 * smoothstep(2.4, 0.5, d) * smoothstep(0.35, 0.12, fwidth(at.y / 0.1));
      float big = grid(1.0, 1.25) * 0.17 * smoothstep(7.0, 1.0, d);
      colour = mix(colour, lineColour, max(small, big) * lines);
      gl_FragColor = vec4(colour, 1.0);
      #include <colorspace_fragment>
    }`,
};

async function loadMesh(id: number): Promise<THREE.BufferGeometry> {
  const response = await fetch(`/api/mesh/${id}`);
  if (!response.ok) throw new Error(`Robot shape ${id} did not load`);
  const data = new THREE.InterleavedBuffer(new Float32Array(await response.arrayBuffer()), 6);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.InterleavedBufferAttribute(data, 3, 0));
  geometry.setAttribute("normal", new THREE.InterleavedBufferAttribute(data, 3, 3));
  return geometry;
}

function shapeOf(part: Part): THREE.BufferGeometry {
  const [a, b, c] = part.size;
  const upright = (g: THREE.BufferGeometry) => g.rotateX(Math.PI / 2); // three.js cylinders lie along y
  if (part.shape === "box") return new RoundedBoxGeometry(2 * a, 2 * b, 2 * c, 3, Math.min(0.012, 0.45 * Math.min(a, b, c)));
  if (part.shape === "cylinder") return upright(turned(a, b));
  if (part.shape === "capsule") return upright(new THREE.CapsuleGeometry(a, 2 * b, 8, 24));
  const ball = new THREE.SphereGeometry(1, 40, 24);
  return part.shape === "sphere" ? ball.scale(a, a, a) : ball.scale(a, b, c);
}

/** A cylinder with softened rims, which catch the light like real ones do. */
function turned(radius: number, half: number): THREE.BufferGeometry {
  const rim = 0.35 * Math.min(radius, half, 0.03);
  const flat = 0.1 * rim; // keeps the shading of the flat sides flat
  const bend = [0, 1, 2, 3, 4].map((i) => [Math.cos((i * Math.PI) / 8), Math.sin((i * Math.PI) / 8)] as const);
  const top = bend.map(([c, s]) => new THREE.Vector2(radius - rim + rim * c, half - rim + rim * s));
  const upper = [new THREE.Vector2(radius, half - rim - flat), ...top, new THREE.Vector2(radius - rim - flat, half), new THREE.Vector2(0, half)];
  const lower = upper.map((p) => new THREE.Vector2(p.x, -p.y)).reverse();
  return new THREE.LatheGeometry([...lower, ...upper], 48);
}

/** A flat line on the floor. */
class Ribbon {
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  private readonly at: THREE.BufferAttribute;
  private readonly tint: THREE.BufferAttribute;

  constructor(
    private readonly most: number, // points
    private readonly width: number,
    private readonly lift: number,
    dashed = false,
  ) {
    const geometry = new THREE.BufferGeometry();
    this.at = new THREE.BufferAttribute(new Float32Array(most * 6), 3).setUsage(THREE.DynamicDrawUsage);
    this.tint = new THREE.BufferAttribute(new Float32Array(most * 8).fill(1), 4).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("position", this.at);
    geometry.setAttribute("color", this.tint);
    const index: number[] = [];
    for (let i = 0; i < most - 1; i++)
      if (!dashed || i % 4 < 2) index.push(2 * i, 2 * i + 2, 2 * i + 1, 2 * i + 1, 2 * i + 2, 2 * i + 3);
    geometry.setIndex(index);
    this.perStep = index.length / (most - 1);
    this.mesh = new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({ transparent: true, vertexColors: true, depthWrite: false, side: THREE.DoubleSide }),
    );
    this.mesh.material.toneMapped = false;
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
  }
  private readonly perStep: number;

  draw(points: Place[], opacity: (share: number) => number, scale: number) {
    const n = Math.min(points.length, this.most);
    this.mesh.visible = n > 1;
    if (n < 2) return;
    for (let i = 0; i < n; i++) {
      const [x, y] = points[i]!;
      const [ax, ay] = points[Math.max(0, i - 1)]!;
      const [bx, by] = points[Math.min(n - 1, i + 1)]!;
      const long = Math.hypot(bx - ax, by - ay) || 1;
      const side = (this.width * 0.5 * scale) / long;
      const [sx, sy] = [-(by - ay) * side, (bx - ax) * side];
      this.at.setXYZ(2 * i, x + sx, y + sy, this.lift);
      this.at.setXYZ(2 * i + 1, x - sx, y - sy, this.lift);
      const seen = opacity(i / (n - 1));
      this.tint.setW(2 * i, seen);
      this.tint.setW(2 * i + 1, seen);
    }
    this.mesh.geometry.setDrawRange(0, Math.floor((n - 1) * this.perStep));
    this.at.needsUpdate = this.tint.needsUpdate = true;
  }
}

type Outline = THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;

/** A line around a shape: the same shape, slightly bigger, seen from the inside. */
function outline({ geometry }: THREE.Mesh): Outline {
  const line: Outline = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: css("--s0"), side: THREE.BackSide, toneMapped: false }));
  geometry.computeBoundingBox();
  const [size, middle] = [new THREE.Vector3(), new THREE.Vector3()];
  geometry.boundingBox!.getSize(size);
  geometry.boundingBox!.getCenter(middle);
  line.scale.set(1 + 0.02 / size.x, 1 + 0.02 / size.y, 1 + 0.02 / size.z);
  line.position.copy(middle).multiply(new THREE.Vector3(1, 1, 1).sub(line.scale));
  return line;
}

/** What is drawn for one robot besides its body. */
class Lane {
  readonly group = new THREE.Group();
  readonly asked = new Ribbon(41, 0.009, 0.006, true);
  readonly actual = new Ribbon(41, 0.012, 0.005);
  readonly trail = new Ribbon(260, 0.009, 0.003);
  readonly tip = new THREE.Mesh(
    new THREE.ShapeGeometry(new THREE.Shape([new THREE.Vector2(0.05, 0), new THREE.Vector2(-0.01, 0.024), new THREE.Vector2(-0.01, -0.024)])),
    new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false }),
  );
  readonly shade: THREE.Mesh;
  readonly past: Place[] = [];
  readonly paints = new Map<string, THREE.MeshStandardMaterial>();
  readonly head = new THREE.Vector3();
  yaw: number | null = null;

  constructor(shadow: THREE.Texture) {
    this.shade = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ map: shadow, transparent: true, depthWrite: false, toneMapped: false }),
    );
    this.shade.renderOrder = -1;
    this.tip.visible = false;
    this.group.add(this.shade, this.trail.mesh, this.asked.mesh, this.actual.mesh, this.tip);
    this.group.visible = false;
  }
}

/** A flag on a pole. The ring around its foot shows how close is close enough. */
class Flag {
  readonly group = new THREE.Group();
  private readonly cloth: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshStandardMaterial>;
  private readonly ring: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private readonly spot: THREE.Mesh<THREE.CircleGeometry, THREE.MeshBasicMaterial>;
  readonly handle: THREE.Mesh; // easier to take hold of than a thin pole

  constructor() {
    const pole = new THREE.Mesh(turned(0.011, 0.46), new THREE.MeshStandardMaterial({ color: 0xd9dde2, roughness: 0.35, metalness: 0.6 }));
    pole.geometry.rotateX(Math.PI / 2);
    pole.position.z = 0.46;
    this.cloth = new THREE.Mesh(
      new THREE.PlaneGeometry(0.4, 0.24, 16, 4).translate(0.2, 0, 0).rotateX(Math.PI / 2),
      new THREE.MeshStandardMaterial({ roughness: 0.75, side: THREE.DoubleSide }),
    );
    this.cloth.position.z = 0.78;
    pole.castShadow = this.cloth.castShadow = true;
    const flat = { transparent: true, depthWrite: false, toneMapped: false };
    this.ring = new THREE.Mesh(new THREE.RingGeometry(REACH - 0.014, REACH, 64), new THREE.MeshBasicMaterial({ ...flat, opacity: 0.9 }));
    this.spot = new THREE.Mesh(new THREE.CircleGeometry(REACH, 64), new THREE.MeshBasicMaterial({ ...flat, opacity: 0.1 }));
    this.ring.position.z = this.spot.position.z = 0.004;
    this.handle = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 0.95, 12).rotateX(Math.PI / 2).translate(0, 0, 0.47));
    this.handle.visible = false; // only for the pointer
    this.group.add(pole, this.cloth, this.ring, this.spot, this.handle);
    this.theme();
  }

  theme() {
    for (const { material } of [this.cloth, this.ring, this.spot]) material.color.copy(css("--s2"));
  }

  /** Let it wave, and light up its foot once someone is there or takes hold of it. */
  draw(now: number, lit: boolean) {
    const at = this.cloth.geometry.attributes.position!;
    for (let i = 0; i < at.count; i++) {
      const x = at.getX(i);
      at.setY(i, 0.09 * x * Math.sin(9 * x - 5 * now) + 0.05 * x * Math.sin(4 * x - 3.1 * now));
    }
    at.needsUpdate = true;
    this.cloth.geometry.computeVertexNormals();
    this.spot.material.opacity += ((lit ? 0.45 : 0.1) - this.spot.material.opacity) * 0.15;
  }

  dispose() {
    for (const mesh of this.group.children as THREE.Mesh[]) {
      mesh.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
    }
  }
}

/** A soft dark spot, for where a body keeps light away from the floor. */
function softSpot(): THREE.Texture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const c = canvas.getContext("2d")!;
  const fade = c.createRadialGradient(64, 64, 0, 64, 64, 64);
  fade.addColorStop(0, "rgba(0,0,0,0.5)");
  fade.addColorStop(0.45, "rgba(0,0,0,0.24)");
  fade.addColorStop(1, "rgba(0,0,0,0)");
  c.fillStyle = fade;
  c.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(canvas);
}

export class Viewer {
  readonly camera = new THREE.PerspectiveCamera(28, 1, 0.05, 90);
  /** Called after every picture, for the labels that lie over it. */
  onFrame: (() => void) | null = null;
  layers: Layers = { motion: true, trail: true, grid: true };

  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private controls: OrbitControls;
  private bodies: THREE.Group[] = [];
  private lanes: Lane[];
  private version = 0;
  private wanted = 0;
  private shown: Scene | null = null;
  private aside = 0; // half the way between two machines side by side
  private lean = 0; // where the view looks: 0 is at the first machine, and 0.5 between the two
  private apart = 0; // metres between the two
  private flies = false;
  private size = 1; // how big the machine is, compared with the dog
  private girth = 1; // the same, seen from above
  private sun = new THREE.DirectionalLight(0xffffff, 2.6);
  private rim = new THREE.DirectionalLight(0xffffff, 0.9);
  private observer: ResizeObserver;
  private floor: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private shadows: THREE.Mesh<THREE.PlaneGeometry, THREE.ShadowMaterial>;
  private labels: { mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>; metres: number }[] = [];
  private middle = new THREE.Vector3(); // what the camera follows: the first machine, or between the two
  private glide: { from: THREE.Vector3; to: THREE.Vector3; aim: THREE.Vector3; goal: THREE.Vector3; start: number } | null = null;
  private things: { mesh: THREE.Mesh; object: number; lane: number }[] = [];
  private places = new Map<number, number>(); // the body of each object
  private flags: Flag[] = []; // one for each robot
  private held: { object: number; lane: number; off: Place } | null = null;
  private shifted: { object: number; to: Place } | null = null; // already moved here, and soon in the simulation
  private readonly pointer = new THREE.Vector2();
  private readonly ray = new THREE.Raycaster();
  hands: Hands | null = null;
  private picked: number | null = null;
  private active = true;
  private stopDrawing: () => void;
  private unseen = false; // a new machine, which the camera hasn't turned to yet
  private home: Side = "corner"; // where the camera goes by itself

  constructor(
    private host: HTMLElement,
    private buffer: FrameBuffer,
    private telemetry: readonly Telemetry[],
  ) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    host.appendChild(this.renderer.domElement);

    this.camera.up.set(0, 0, 1); // MuJoCo's z axis points up
    const soft = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    room.rotation.x = Math.PI / 2; // the room is built with y up
    this.scene.environment = soft.fromScene(room, 0.03).texture;
    soft.dispose();

    this.floor = new THREE.Mesh(
      new THREE.PlaneGeometry(FLOOR_METRES, FLOOR_METRES),
      new THREE.ShaderMaterial({
        ...FLOOR,
        toneMapped: false,
        uniforms: {
          floorColour: { value: new THREE.Color() },
          farColour: { value: new THREE.Color() },
          lineColour: { value: new THREE.Color() },
          middle: { value: new THREE.Vector2() },
          reach: { value: 3 },
          lines: { value: 1 },
        },
      }),
    );
    this.floor.renderOrder = -3;
    this.shadows = new THREE.Mesh(
      new THREE.PlaneGeometry(FLOOR_METRES, FLOOR_METRES),
      new THREE.ShadowMaterial({ opacity: 0.3, toneMapped: false, depthWrite: false }),
    );
    this.shadows.position.z = 0.001;
    this.shadows.renderOrder = -2;
    this.shadows.receiveShadow = true;
    this.scene.add(this.floor, this.shadows);

    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    Object.assign(this.sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.5, far: 14 });
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.004;
    this.sun.shadow.radius = 5;
    this.scene.add(this.sun, this.sun.target, this.rim, this.rim.target);

    const spot = softSpot();
    this.lanes = [new Lane(spot), new Lane(spot)];
    this.scene.add(...this.lanes.map((l) => l.group));

    this.grasp(this.renderer.domElement); // before the controls, which would turn the view
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 0.5;
    this.controls.maxDistance = 12;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.02; // never look from under the floor
    this.controls.addEventListener("start", () => (this.glide = null));
    this.theme();
    this.look("corner", { smooth: false });

    // Text drawn before its font has loaded would keep the wrong letters for good.
    void document.fonts.load(LABEL_FONT, "0123456789 m").finally(() => this.makeLabels());
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    this.stopDrawing = drawing(() => this.draw());
  }

  /** Drag an object over the floor, or click beside it to let it go. */
  private grasp(canvas: HTMLCanvasElement) {
    let down: Place | null = null;
    const point = (e: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      this.pointer.set(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2);
    };
    canvas.addEventListener("pointerdown", (e) => {
      if (!this.hands || e.button) return;
      point(e);
      down = [e.clientX, e.clientY];
      const thing = this.under();
      const spot = thing && this.floorAt();
      if (!thing || !spot) return;
      const at = this.placeOf(thing.lane, thing.object)!;
      this.held = { object: thing.object, lane: thing.lane, off: [at.x - spot[0], at.y - spot[1]] };
      this.controls.enabled = false;
      canvas.setPointerCapture(e.pointerId);
      this.hands.pick(thing.object);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!this.hands) return;
      point(e);
      if (!e.buttons) canvas.style.cursor = this.under() ? "move" : "";
    });
    const drop = (e: PointerEvent) => {
      const still = down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4;
      if (still && !this.held) this.hands?.pick(null);
      down = this.held = null;
      this.controls.enabled = true;
    };
    canvas.addEventListener("pointerup", drop);
    canvas.addEventListener("pointercancel", drop);
  }

  private bodyOf = (lane: number, object: number) =>
    this.bodies[(lane * this.bodies.length) / (this.shown?.lanes ?? 1) + (this.places.get(object) ?? NaN)];

  private placeOf = (lane: number, object: number) =>
    object === FLAG ? this.flags[lane]?.group.position : this.bodyOf(lane, object)?.position;

  /** The object under the pointer. */
  private under(): { object: number; lane: number } | undefined {
    this.ray.setFromCamera(this.pointer, this.camera);
    const lane = this.flags.findIndex((f) => this.ray.intersectObject(f.handle, false).length);
    if (lane >= 0) return { object: FLAG, lane };
    const [first] = this.ray.intersectObjects(this.things.map((t) => t.mesh), false);
    return first ? this.things.find((t) => t.mesh === first.object) : undefined;
  }

  /** The spot of the floor under the pointer. */
  private floorAt(): Place | null {
    this.ray.setFromCamera(this.pointer, this.camera);
    const spot = this.ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1)), new THREE.Vector3());
    return spot && [spot.x, spot.y];
  }

  /** Show an object at its new place before the simulation has it. */
  shift(object: number, to: Place) {
    this.shifted = { object, to };
  }

  private drag() {
    if (!this.held || !this.hands) return;
    const { object, lane, off } = this.held;
    const spot = this.floorAt();
    if (!spot || Math.hypot(spot[0] - this.middle.x, spot[1] - this.middle.y) > 12) return; // pointing at the sky
    const to: Place = [spot[0] + off[0], spot[1] + off[1] + 2 * this.aside * lane];
    const last = this.shifted?.object === object ? this.shifted.to : null;
    const now = this.placeOf(lane, object);
    if (!now) return;
    const [x, y] = last ?? [now.x, now.y + 2 * this.aside * lane];
    if (Math.hypot(to[0] - x, to[1] - y) > 0.036) this.hands.move(object, to); // more than its snapping can explain
  }

  /** Take the colours of the page. */
  theme() {
    const { floorColour, farColour, lineColour } = this.floor.material.uniforms;
    floorColour!.value = css("--floor");
    farColour!.value = css("--far");
    lineColour!.value = css("--grid");
    this.scene.background = css("--far");
    const light = document.documentElement.dataset.theme === "light";
    this.shadows.material.opacity = light ? 0.2 : 0.34;
    this.scene.environmentIntensity = light ? 0.62 : 0.42;
    this.sun.intensity = light ? 2.1 : 1.9;
    this.lanes.forEach((lane, i) => {
      const own = css(i ? "--s1" : "--s0");
      lane.actual.mesh.material.color.copy(own);
      lane.tip.material.color.copy(own);
      lane.trail.mesh.material.color.copy(own);
      lane.asked.mesh.material.color.copy(css("--text"));
      for (const [name, paint] of lane.paints) if (name.startsWith("accent")) paint.color.copy(own);
    });
    this.flags.forEach((f) => f.theme());
    for (const label of this.labels) label.metres = NaN; // drawn again in the new colour
  }

  /** Draw only while it can be seen. */
  run(active: boolean) {
    if (active === this.active) return;
    this.active = active;
    this.stopDrawing();
    if (active) this.stopDrawing = drawing(() => this.draw());
  }

  private makeLabels() {
    for (let i = 0; i < LABELS; i++) {
      const canvas = document.createElement("canvas");
      canvas.width = 256;
      canvas.height = 80;
      const map = new THREE.CanvasTexture(canvas);
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = 8;
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(0.256, 0.08),
        new THREE.MeshBasicMaterial({ map, transparent: true, opacity: 0.55, depthWrite: false, toneMapped: false }),
      );
      this.labels.push({ mesh, metres: NaN });
      this.scene.add(mesh);
    }
  }

  /** Distances from the start, written along the way. */
  private moveLabels(x: number) {
    const near = Math.round(x);
    for (let m = near - 6; m <= near + 6 && this.labels.length; m++) {
      const label = this.labels[((m % LABELS) + LABELS) % LABELS]!;
      label.mesh.visible = this.layers.grid;
      label.mesh.rotation.z = this.camera.position.y > this.controls.target.y ? Math.PI : 0; // readable from both sides
      if (label.metres === m) continue;
      label.metres = m;
      const map = label.mesh.material.map!;
      const canvas = map.image as HTMLCanvasElement;
      const c = canvas.getContext("2d")!;
      c.clearRect(0, 0, canvas.width, canvas.height);
      c.fillStyle = `#${css("--grid").getHexString()}`;
      c.font = LABEL_FONT;
      c.textBaseline = "middle";
      c.fillText(`${m} m`, 4, 42);
      map.needsUpdate = true;
      label.mesh.position.set(m + 0.145, -0.95, 0.002);
    }
  }

  private paint(lane: number, role: Role | string, alpha: number): THREE.MeshStandardMaterial {
    const { paints } = this.lanes[lane]!;
    const known = paints.get(`${role} ${alpha}`);
    if (known) return known;
    const looks: Record<string, THREE.MeshStandardMaterialParameters> = {
      body: { color: 0xc3c8ce, roughness: 0.46, metalness: 0.18 },
      dark: { color: 0x2c3036, roughness: 0.5, metalness: 0.25 },
      accent: { color: css(lane ? "--s1" : "--s0"), roughness: 0.4, metalness: 0.05 },
    };
    const made = new THREE.MeshStandardMaterial(looks[role] ?? { color: role, roughness: 0.5, metalness: 0.05 });
    if (alpha < 1) Object.assign(made, { transparent: true, opacity: alpha, depthWrite: false });
    paints.set(`${role} ${alpha}`, made);
    return made;
  }

  private paintThing(part: Part): THREE.MeshStandardMaterial {
    if (part.kind === "ice")
      return new THREE.MeshPhysicalMaterial({
        color: 0xbfe0ee, roughness: 0.06, metalness: 0, transparent: true, opacity: 0.5, clearcoat: 1,
      }); // prettier-ignore
    return new THREE.MeshStandardMaterial({ color: part.movable ? 0xcdb58a : 0x8d949c, roughness: 0.75 });
  }

  /** Draw another scene. Poses are ignored until they belong to it. */
  async load(scene: Scene) {
    this.wanted = scene.version;
    const ids = [...new Set(scene.parts.filter((p) => p.shape === "mesh").map((p) => p.mesh))];
    const meshes = new Map(await Promise.all(ids.map(async (id) => [id, await loadMesh(id)] as const)));
    if (this.wanted !== scene.version) return; // a newer scene is on its way
    this.unload();
    const shapes = scene.parts.map((p) => (p.shape === "mesh" ? meshes.get(p.mesh)! : shapeOf(p)));
    this.places = objectPlaces(scene.bodies);
    const objects = new Map([...this.places].map(([object, body]) => [body, object]));
    this.shifted = null;
    for (let lane = 0; lane < scene.lanes; lane++) {
      const bodies = scene.bodies.map(() => {
        const body = new THREE.Group();
        body.visible = false; // until the first pose arrives
        return body;
      });
      scene.parts.forEach((part, i) => {
        const [red, green, blue] = part.colour;
        const own = new THREE.Color().setRGB(red, green, blue, THREE.SRGBColorSpace);
        const role = DOG[part.kind] ?? (blue > 0.8 && red < 0.4 ? "accent" : `#${own.getHexString()}`);
        const mesh = new THREE.Mesh(shapes[i], part.object ? this.paintThing(part) : this.paint(lane, role, part.alpha));
        const [w, x, y, z] = part.quat;
        mesh.position.set(...part.pos);
        mesh.quaternion.set(x, y, z, w);
        mesh.castShadow = part.kind !== "ice" && part.alpha === 1;
        mesh.receiveShadow = true;
        bodies[part.body]!.add(mesh);
        if (part.object) this.things.push({ mesh, object: objects.get(part.body)!, lane });
      });
      this.bodies.push(...bodies);
      this.lanes[lane]!.past.length = 0;
      this.lanes[lane]!.yaw = null;
    }
    this.scene.add(...this.bodies);
    const aside = scene.lanes > 1 ? scene.lane_gap / 2 : 0;
    if (scene.flag)
      for (let lane = 0; lane < scene.lanes; lane++) {
        const [x, y, z] = scene.flag;
        const flag = new Flag();
        flag.group.position.set(x, y - 2 * aside * lane, z);
        this.flags.push(flag);
        this.scene.add(flag.group);
      }
    const fresh = this.shown?.robot.id !== scene.robot.id || this.aside !== aside;
    this.shown = scene;
    this.aside = aside;
    this.flies = scene.robot.kind === "rotors";
    const { reach, tall } = scene.robot;
    this.girth = Math.max(0.35, reach / DOG_REACH);
    this.size = this.flies ? this.girth : Math.max(this.girth, (0.8 * tall) / DOG_REACH);
    if (fresh) this.middle.z = this.flies ? scene.robot.height : 0;
    this.version = scene.version;
    this.pick(this.picked);
    if (fresh) this.unseen = true;
  }

  private unload() {
    for (const body of this.bodies) {
      this.scene.remove(body);
      for (const mesh of body.children as THREE.Mesh[]) mesh.geometry.dispose();
    }
    for (const { mesh } of this.things) (mesh.material as THREE.Material).dispose();
    this.bodies = [];
    this.things = [];
    for (const flag of this.flags) {
      this.scene.remove(flag.group);
      flag.dispose();
    }
    this.flags = [];
  }

  /** Light up one object of the world. */
  pick(object: number | null) {
    this.picked = object;
    for (const { mesh, ...thing } of this.things) {
      const old = mesh.children[0] as Outline | undefined;
      if ((thing.object === object) === !!old) continue;
      if (old) {
        mesh.remove(old);
        old.material.dispose();
      } else mesh.add(outline(mesh));
    }
  }

  /** How far the camera stands from what it looks at. Two machines need more room than one. */
  private away = () => (1.95 + 1.9 * this.lean * this.apart) * this.size;

  /** The view for a screen: the robot itself, or the road ahead of it where the objects are. */
  settle(home: Side) {
    this.home = home;
    this.look();
  }

  /** From one side of the robot, or of the world with `yaw: 0`. */
  look(from = this.home, { smooth = true, yaw = this.lanes[0]!.yaw ?? 0 } = {}) {
    const ahead = from === "road" ? 1.1 : 0;
    const { x, y } = this.middle.clone().add(new THREE.Vector3(ahead, 0, 0).applyAxisAngle(this.camera.up, yaw));
    const up = this.flies ? this.middle.z || 1 : 0;
    const lift = up ? 0.8 * up : 0.55 * (this.shown?.robot.tall ?? 0.36); // low enough to see the shadow of something that flies
    const goal = new THREE.Vector3(x, y, lift);
    const away = this.away() + 0.95 * up;
    const way = {
      corner: [0.66, -0.68, 0.32],
      front: [1, 0, 0.1],
      side: [0, -1, 0.1],
      top: [-0.001, 0, 1],
      road: [-0.74, 0.46, 0.44], // the lesson lies in the other corner
    }[from] as [number, number, number];
    const wide = this.flags.length && from === "corner" ? 1.7 : 1; // on a course, see what lies around it
    if (wide > 1) way[2] = 0.75;
    const back = ({ top: 1.3, road: 2.3 }[from as string] ?? 1) * wide;
    const to = new THREE.Vector3(...way).applyAxisAngle(this.camera.up, yaw).normalize().multiplyScalar(away * back).add(goal);
    if (!smooth) {
      this.controls.target.copy(goal);
      this.camera.position.copy(to);
      this.controls.update();
    } else
      this.glide = { from: this.camera.position.clone(), to, aim: this.controls.target.clone(), goal, start: seconds() };
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    // Keep the whole machine in sight when the view is narrow
    this.camera.fov = Math.min(60, 28 * Math.max(1, 1.25 / this.camera.aspect));
    this.camera.updateProjectionMatrix();
    if (this.active) this.draw();
  }

  private draw() {
    const now = seconds();
    const poses = this.buffer.sample(now);
    if (poses && this.buffer.version === this.version && poses.length === this.bodies.length * 7) {
      this.bodies.forEach((body, i) => {
        const o = i * 7;
        body.visible = true;
        body.position.set(poses[o]!, poses[o + 1]!, poses[o + 2]!);
        body.quaternion.set(poses[o + 4]!, poses[o + 5]!, poses[o + 6]!, poses[o + 3]!);
      });
      const each = this.bodies.length / (this.shown?.lanes ?? 1);
      this.drag();
      if (this.shifted) {
        const { object, to } = this.shifted;
        this.lanes.forEach((_, lane) => this.placeOf(lane, object)?.setX(to[0]).setY(to[1] - 2 * this.aside * lane));
      }
      const [mine, other] = [this.bodies[0]!.position, this.bodies[each]?.position];
      const before = this.away();
      const [apart, most] = [other ? mine.distanceTo(other) : 0, 3 * this.aside + 0.9];
      const speed = this.unseen ? 1 : 0.05;
      this.apart += (Math.min(apart, most) - this.apart) * speed;
      this.lean += ((other && apart < most ? 0.5 : 0) - this.lean) * speed; // or one got left behind
      const { x, y, z } = other ? mine.clone().lerp(other, this.lean) : mine;
      this.follow(x, y, this.flies ? z : 0, this.away() / before);
      this.lanes.forEach((lane, i) => {
        const body = this.bodies[i * each];
        lane.group.visible = !!body;
        if (body) this.drawLane(lane, i, body);
        const flag = this.flags[i];
        const there = body && flag && Math.hypot(body.position.x - flag.group.position.x, body.position.y - flag.group.position.y) < REACH;
        flag?.draw(now, !!there || this.picked === FLAG);
      });
    }
    if (this.glide) {
      const share = Math.min(1, (now - this.glide.start) / 0.35);
      const eased = 1 - (1 - share) ** 3;
      this.camera.position.lerpVectors(this.glide.from, this.glide.to, eased);
      this.controls.target.lerpVectors(this.glide.aim, this.glide.goal, eased);
      if (share === 1) this.glide = null;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.onFrame?.();
  }

  private drawLane(lane: Lane, i: number, body: THREE.Group) {
    const { x, y, z } = body.position;
    const nose = new THREE.Vector3(1, 0, 0).applyQuaternion(body.quaternion);
    const turned = Math.atan2(nose.y, nose.x);
    const before = lane.yaw ?? turned;
    const first = this.unseen && i === 0;
    lane.yaw = before + Math.atan2(Math.sin(turned - before), Math.cos(turned - before)) * 0.12;
    lane.head.set(x, y, z + 0.24 * this.size);
    if (first) {
      this.unseen = false;
      this.look(this.home, { smooth: false });
    }

    const up = this.flies ? Math.max(0, z) : 0;
    (lane.shade.material as THREE.MeshBasicMaterial).opacity = 1 / (1 + 1.6 * up);
    lane.shade.position.set(x, y, 0.0015);
    lane.shade.rotation.z = lane.yaw;
    lane.shade.scale.set(1.05 * this.girth * (1 + up * 0.4), 0.72 * this.girth * (1 + up * 0.4), 1);

    const last = lane.past.at(-1);
    if (last && Math.hypot(x - last[0], y - last[1]) > 0.6) lane.past.length = 0; // it was put back
    if (!lane.past.length || Math.hypot(x - lane.past.at(-1)![0], y - lane.past.at(-1)![1]) > 0.02) lane.past.push([x, y]);
    if (lane.past.length > 250) lane.past.shift();
    lane.trail.draw(this.layers.trail ? lane.past : [], (s) => 0.5 * s, this.girth);

    const s = this.telemetry[i]?.samples.at(-1);
    const asked = this.layers.motion && s ? arc([x, y], lane.yaw, s.asked, s.turn, 0.45 * this.girth) : [];
    const actual = this.layers.motion && s ? arc([x, y], lane.yaw, s.speed, s.turning, 0.45 * this.girth) : [];
    lane.asked.draw(asked, () => 0.6, this.girth);
    lane.actual.draw(actual, () => 0.95, this.girth);
    lane.tip.scale.setScalar(this.girth);
    lane.tip.visible = actual.length > 1;
    if (actual.length > 1) {
      const [end, prior] = [actual.at(-1)!, actual.at(-2)!];
      lane.tip.position.set(end[0], end[1], 0.0055);
      lane.tip.rotation.z = Math.atan2(end[1] - prior[1], end[0] - prior[0]);
    }
  }

  /** Move the camera and the light along with the robot. */
  private follow(x: number, y: number, z: number, grow: number) {
    const dx = x - this.middle.x;
    const dy = y - this.middle.y;
    // Height follows gently, so a hovering machine still looks like it bobs.
    const dz = this.flies && this.middle.z ? (z - this.middle.z) * 0.08 : 0;
    this.middle.set(x, y, this.flies ? this.middle.z + dz : 0);
    const moved = [this.camera.position, this.controls.target];
    if (this.glide) moved.push(this.glide.from, this.glide.to, this.glide.aim, this.glide.goal);
    for (const v of moved) {
      v.x += dx;
      v.y += dy;
      v.z += dz;
    }
    const views = [[this.camera.position, this.controls.target]];
    if (this.glide) views.push([this.glide.from, this.glide.aim], [this.glide.to, this.glide.goal]);
    if (grow !== 1) for (const [eye, aim] of views) eye!.sub(aim!).multiplyScalar(grow).add(aim!);
    this.floor.position.set(x, y, 0);
    this.shadows.position.set(x, y, 0.001);
    const { middle, reach, lines } = this.floor.material.uniforms;
    middle!.value.set(x, y);
    reach!.value = 2.6 + this.aside;
    lines!.value = this.layers.grid ? 1 : 0;
    this.sun.position.set(x - 1.6, y - 3, 6);
    this.sun.target.position.set(x, y, 0);
    this.rim.position.set(x - 3, y + 4, 3);
    this.rim.target.position.set(x, y, 0);
    this.moveLabels(x);
  }

  /** Where one machine's name belongs, in pixels of the view. */
  tag(lane: number): { x: number; y: number } | null {
    const spot = this.lanes[lane];
    if (!spot?.group.visible) return null;
    const p = spot.head.clone().project(this.camera);
    if (p.z > 1) return null;
    return { x: ((p.x + 1) / 2) * this.host.clientWidth, y: ((1 - p.y) / 2) * this.host.clientHeight };
  }

  /** What is on screen, as a JPEG. */
  picture(): Promise<Blob | null> {
    this.draw();
    return new Promise((done) => this.renderer.domElement.toBlob(done, "image/jpeg", 0.92));
  }

  stream(): MediaStream {
    return this.renderer.domElement.captureStream(30);
  }

  dispose() {
    this.stopDrawing();
    this.observer.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
