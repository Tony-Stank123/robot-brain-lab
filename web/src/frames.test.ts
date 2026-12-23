import { describe, expect, it } from "vitest";
import { FrameBuffer, objectPlaces, parseFrame } from "./frames";

function frame(seq: number, time: number, x: number, quat = [1, 0, 0, 0]) {
  const bytes = new ArrayBuffer(16 + 7 * 4);
  const view = new DataView(bytes);
  view.setUint32(0, seq, true);
  view.setFloat64(8, time, true);
  [x, 0, 0, ...quat].forEach((v, i) => view.setFloat32(16 + i * 4, v, true));
  return parseFrame(bytes);
}

describe("parseFrame", () => {
  it("reads the layout written by view.py", () => {
    const f = frame(7, 1.5, 2);
    expect([f.seq, f.time, f.poses.length, f.poses[0]]).toEqual([7, 1.5, 7, 2]);
  });
});

describe("FrameBuffer", () => {
  it("blends between two frames so 50 updates a second look smooth", () => {
    const b = new FrameBuffer(0.04);
    b.add(frame(1, 1.0, 0), 10.0);
    b.add(frame(2, 1.02, 1), 10.02);
    b.add(frame(3, 1.04, 2), 10.04);
    // 40 ms behind the newest frame, plus 10 ms since it arrived: time 1.01, halfway
    expect(b.sample(10.05)![0]).toBeCloseTo(0.5);
  });

  it("holds the last pose when frames stop", () => {
    const b = new FrameBuffer(0.04);
    b.add(frame(1, 1.0, 0), 10.0);
    b.add(frame(2, 1.02, 1), 10.02);
    expect(b.sample(99)![0]).toBeCloseTo(1);
  });

  it("jumps straight to the new pose after a restart instead of sliding back", () => {
    const b = new FrameBuffer(0.04);
    b.add(frame(1, 5.0, 9), 10.0);
    b.add(frame(2, 0.0, 0), 10.02);
    expect(b.sample(10.02)![0]).toBe(0);
  });

  it("takes the short way round when blending rotations", () => {
    const b = new FrameBuffer(0);
    b.add(frame(1, 1.0, 0, [1, 0, 0, 0]), 10.0);
    b.add(frame(2, 1.02, 0, [-1, 0, 0, 0]), 10.0); // the same rotation, opposite sign
    const q = b.sample(9.99)!.slice(3, 7);
    expect(Math.hypot(...q)).toBeCloseTo(1);
  });

  it("has nothing to show before the first frame", () => {
    expect(new FrameBuffer(0.04).sample(1)).toBeNull();
  });
});

it("an object is found by its name, because the simulation puts the fixed ones first", () => {
  const places = objectPlaces(["trunk", "leg", "object2", "object3", "object0", "object1"]);
  expect([0, 1, 2, 3].map((i) => places.get(i))).toEqual([4, 5, 2, 3]);
  expect(places.size).toBe(4);
});
