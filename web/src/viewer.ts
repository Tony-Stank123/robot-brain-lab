/** The 3D view: a robot on a cutting mat. Draws poses it is given and knows no physics. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { FrameBuffer } from "./frames";
import { seconds } from "./live";

interface Part {
  body: number;
  kind: string;
  object: boolean;
  shape: "mesh" | "box" | "sphere" | "cylinder" | "capsule" | "ellipsoid";
  mesh: number;
  size: [number, number, number]; // half sizes, or radius and half length
  colour: [number, number, number];
  pos: [number, number, number];
  quat: [number, number, number, number]; // w, x, y, z
}

export interface Scene {
  version: number;
  lanes: number;
  lane_gap: number;
  robot: { id: string; name: string; kind: string; licence: string; citation: string; height: number };
  bodies: string[];
  feet: string[];
  parts: Part[];
}

const SURROUND = 0x12332d;
const DOG: Record<string, number> = { trunk: 0xf4ead4, hip: 0x26324d, thigh: 0xf7b733, calf: 0x26324d };
const RIVAL = 0x7fb7e8; // replaces marigold on the second machine
const MARIGOLD = 0xf7b733;
const THINGS: Record<string, number> = { ice: 0xbfe6f2, ball: 0xe8734a, ramp: 0x8b9d77, stairs: 0x8b9d77, gate: 0xe8734a };
const THING = 0xc9a77c;
const MAT_METRES = 40;
const LABEL_FONT = "600 72px 'Bricolage Grotesque Variable', sans-serif";

/** One square metre of mat: a line every 10 cm, and a bold one every metre. */
function matTexture(): THREE.Texture {
  const size = 1024;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const c = canvas.getContext("2d")!;
  c.fillStyle = "#1f6153";
  c.fillRect(0, 0, size, size);
  for (let i = 0; i <= 10; i++) {
    const bold = i % 10 === 0;
    c.fillStyle = bold ? "rgba(226,240,170,0.75)" : `rgba(226,240,170,${i === 5 ? 0.3 : 0.16})`;
    const width = bold ? 10 : 3;
    const at = (i / 10) * size - width / 2;
    c.fillRect(at, 0, width, size);
    c.fillRect(0, at, size, width);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(MAT_METRES, MAT_METRES);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function metreLabel(metres: number): THREE.Mesh {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 96;
  const c = canvas.getContext("2d")!;
  c.fillStyle = "#e2f0aa";
  c.font = LABEL_FONT;
  c.textBaseline = "middle";
  c.fillText(`${metres} m`, 8, 50);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const label = new THREE.Mesh(
    new THREE.PlaneGeometry(0.24, 0.09),
    new THREE.MeshBasicMaterial({ map, transparent: true, opacity: 0.85, depthWrite: false }),
  );
  label.position.set(metres + 0.17, -0.44, 0.004);
  return label;
}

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
  if (part.shape === "box") return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
  if (part.shape === "cylinder") return upright(new THREE.CylinderGeometry(a, a, 2 * b, 36));
  if (part.shape === "capsule") return upright(new THREE.CapsuleGeometry(a, 2 * b, 8, 20));
  const ball = new THREE.SphereGeometry(1, 32, 20);
  return part.shape === "sphere" ? ball.scale(a, a, a) : ball.scale(a, b, c);
}

export class Viewer {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
  private controls: OrbitControls;
  private bodies: THREE.Group[] = [];
  private version = 0;
  private wanted = 0;
  private height = 0.28;
  private aside = 0; // how far the middle of the Arena is from the first machine
  private flies = false;
  private sun = new THREE.DirectionalLight(0xfff1d6, 3.2);
  private observer: ResizeObserver;
  private mat: THREE.Mesh;
  private lastTrunk = new THREE.Vector3();

  constructor(
    private host: HTMLElement,
    private buffer: FrameBuffer,
  ) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    host.appendChild(this.renderer.domElement);

    this.camera.up.set(0, 0, 1); // MuJoCo's z axis points up
    this.scene.background = new THREE.Color(SURROUND);
    this.scene.fog = new THREE.Fog(SURROUND, 7, 18);

    this.mat = new THREE.Mesh(
      new THREE.PlaneGeometry(MAT_METRES, MAT_METRES),
      new THREE.MeshStandardMaterial({ map: matTexture(), roughness: 0.95 }),
    );
    this.mat.receiveShadow = true;
    this.scene.add(this.mat);
    // Text drawn before its font has loaded would keep the wrong letters for good.
    void document.fonts.load(LABEL_FONT, "0123456789 m").finally(() => {
      for (let m = -5; m <= 10; m++) this.scene.add(metreLabel(m));
    });

    this.scene.add(new THREE.HemisphereLight(0xdff5ee, 0x2a5a4f, 1.6));
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    Object.assign(this.sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.5, far: 14 });
    this.sun.shadow.bias = -0.0005;
    this.scene.add(this.sun, this.sun.target);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.6;
    this.controls.maxDistance = 10;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03; // never look from under the mat
    this.centre();

    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    this.renderer.setAnimationLoop(() => this.draw());
  }

  /** Draw another scene. Poses are ignored until they belong to it. */
  async load(scene: Scene) {
    this.wanted = scene.version;
    const ids = [...new Set(scene.parts.filter((p) => p.shape === "mesh").map((p) => p.mesh))];
    const meshes = new Map(await Promise.all(ids.map(async (id) => [id, await loadMesh(id)] as const)));
    if (this.wanted !== scene.version) return; // a newer scene is on its way
    this.unload();
    const paints = new Map<number, THREE.Material>();
    const paint = (color: number) => {
      if (!paints.has(color))
        paints.set(color, new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.05 }));
      return paints.get(color)!;
    };
    const shapes = scene.parts.map((p) => (p.shape === "mesh" ? meshes.get(p.mesh)! : shapeOf(p)));
    for (let lane = 0; lane < scene.lanes; lane++) {
      const bodies = scene.bodies.map(() => {
        const body = new THREE.Group();
        body.visible = false; // until the first pose arrives
        return body;
      });
      scene.parts.forEach((part, i) => {
        const own = new THREE.Color().setRGB(...part.colour, THREE.SRGBColorSpace).getHex();
        let color = part.object ? (THINGS[part.kind] ?? THING) : (DOG[part.kind] ?? own);
        const [red, green, blue] = part.colour;
        const accent = color === MARIGOLD || (!part.object && red > 0.9 && green < 0.8 && blue < 0.4);
        if (lane && accent) color = RIVAL;
        const mesh = new THREE.Mesh(shapes[i], paint(color));
        const [w, x, y, z] = part.quat;
        mesh.position.set(...part.pos);
        mesh.quaternion.set(x, y, z, w);
        mesh.castShadow = part.kind !== "ice";
        mesh.receiveShadow = true;
        bodies[part.body]!.add(mesh);
      });
      this.bodies.push(...bodies);
    }
    this.scene.add(...this.bodies);
    const aside = scene.lanes > 1 ? scene.lane_gap / 2 : 0;
    const fresh = this.height !== scene.robot.height || this.aside !== aside;
    this.height = scene.robot.height;
    this.aside = aside;
    this.flies = scene.robot.kind === "rotors";
    if (fresh) this.lastTrunk.z = this.flies ? this.height : 0;
    this.version = scene.version;
    if (fresh) this.centre();
  }

  private unload() {
    for (const body of this.bodies) {
      this.scene.remove(body);
      for (const mesh of body.children as THREE.Mesh[]) {
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
      }
    }
    this.bodies = [];
  }

  centre() {
    const { x, y } = this.lastTrunk;
    const z = this.flies ? this.lastTrunk.z || this.height : 0.2;
    const away = 1 + 0.8 * this.aside;
    this.controls.target.set(x, y - this.aside, z);
    this.camera.position.set(x + 1.25 * away, y - this.aside - 1.35 * away, z + 0.55 * away);
    this.controls.update();
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.fov = w < h ? 46 : 32; // keep the whole dog in view on narrow windows
    this.camera.updateProjectionMatrix();
  }

  private draw() {
    const poses = this.buffer.sample(seconds());
    if (poses && this.buffer.version === this.version && poses.length === this.bodies.length * 7) {
      this.bodies.forEach((body, i) => {
        const o = i * 7;
        body.visible = true;
        body.position.set(poses[o]!, poses[o + 1]!, poses[o + 2]!);
        body.quaternion.set(poses[o + 4]!, poses[o + 5]!, poses[o + 6]!, poses[o + 3]!);
      });
      this.follow(poses[0]!, poses[1]!, this.flies ? poses[2]! : 0);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Move the camera and light along with the robot. */
  private follow(x: number, y: number, z: number) {
    const dx = x - this.lastTrunk.x;
    const dy = y - this.lastTrunk.y;
    // Height follows gently, so a hovering machine still looks like it bobs.
    const dz = this.flies && this.lastTrunk.z ? (z - this.lastTrunk.z) * 0.08 : z - this.lastTrunk.z;
    this.lastTrunk.set(x, y, this.lastTrunk.z + dz);
    for (const v of [this.camera.position, this.controls.target]) {
      v.x += dx;
      v.y += dy;
      if (this.flies) v.z += dz;
    }
    // The mat goes along too, a whole metre at a time so its lines stay where they are.
    this.mat.position.set(Math.round(x), Math.round(y), 0);
    this.sun.position.set(x + 2.4, y - 3.2, 6);
    this.sun.target.position.set(x, y, 0);
  }

  dispose() {
    this.renderer.setAnimationLoop(null);
    this.observer.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
