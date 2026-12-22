/** The 3D view: a robot on a cutting mat. Draws poses it is given and knows no physics. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { FrameBuffer } from "./frames";
import { seconds } from "./live";

interface Part {
  body: number;
  kind: "trunk" | "hip" | "thigh" | "calf";
  mesh: number;
  pos: [number, number, number];
  quat: [number, number, number, number]; // w, x, y, z
}

export interface Scene {
  robot: { id: string; name: string; licence: string; citation: string };
  bodies: string[];
  feet: string[];
  parts: Part[];
}

const SURROUND = 0x12332d;
const PAINT = { trunk: 0xf4ead4, hip: 0x26324d, thigh: 0xf7b733, calf: 0x26324d };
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

export class Viewer {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
  private controls: OrbitControls;
  private bodies: THREE.Group[] = [];
  private sun = new THREE.DirectionalLight(0xfff1d6, 3.2);
  private observer: ResizeObserver;
  private mat: THREE.Mesh;
  private lastTrunk = new THREE.Vector3(0, 0, 0.28);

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
    this.scene.fog = new THREE.Fog(SURROUND, 4, 13);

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
    this.sun.shadow.mapSize.set(2048, 2048);
    Object.assign(this.sun.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.5, far: 8 });
    this.sun.shadow.bias = -0.0005;
    this.scene.add(this.sun, this.sun.target);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.6;
    this.controls.maxDistance = 6;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03; // never look from under the mat
    this.centre();

    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    this.renderer.setAnimationLoop(() => this.draw());
  }

  async load(scene: Scene) {
    const material = (color: number) =>
      new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.05 });
    const paint = {
      trunk: material(PAINT.trunk),
      hip: material(PAINT.hip),
      thigh: material(PAINT.thigh),
      calf: material(PAINT.calf),
    };
    const ids = [...new Set(scene.parts.map((p) => p.mesh))];
    const shapes = new Map(await Promise.all(ids.map(async (id) => [id, await loadMesh(id)] as const)));
    this.bodies = scene.bodies.map(() => {
      const body = new THREE.Group();
      body.visible = false; // until the first pose arrives
      return body;
    });
    for (const part of scene.parts) {
      const mesh = new THREE.Mesh(shapes.get(part.mesh), paint[part.kind]);
      const [w, x, y, z] = part.quat;
      mesh.position.set(...part.pos);
      mesh.quaternion.set(x, y, z, w);
      mesh.castShadow = mesh.receiveShadow = true;
      this.bodies[part.body]!.add(mesh);
    }
    this.scene.add(...this.bodies);
  }

  centre() {
    const { x, y } = this.lastTrunk;
    this.controls.target.set(x, y, 0.2);
    this.camera.position.set(x + 1.25, y - 1.35, 0.75);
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
    if (poses) {
      this.bodies.forEach((body, i) => {
        const o = i * 7;
        body.visible = true;
        body.position.set(poses[o]!, poses[o + 1]!, poses[o + 2]!);
        body.quaternion.set(poses[o + 4]!, poses[o + 5]!, poses[o + 6]!, poses[o + 3]!);
      });
      this.follow(poses[0]!, poses[1]!);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Move the camera and light along with the robot. */
  private follow(x: number, y: number) {
    const dx = x - this.lastTrunk.x;
    const dy = y - this.lastTrunk.y;
    this.lastTrunk.set(x, y, 0.28);
    for (const v of [this.camera.position, this.controls.target]) {
      v.x += dx;
      v.y += dy;
    }
    // The mat goes along too, a whole metre at a time so its lines stay where they are.
    this.mat.position.set(Math.round(x), Math.round(y), 0);
    this.sun.position.set(x + 1.2, y - 1.6, 3);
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
