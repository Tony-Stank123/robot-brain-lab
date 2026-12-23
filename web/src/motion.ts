/** Where a robot ends up if it keeps its speed and turning. Used for the lines on the floor. */

export type Place = [x: number, y: number];

const AHEAD = 1.2; // seconds
const STEPS = 40;

/** The path of the next seconds. Turning on the spot becomes an arc around the robot instead. */
export function arc([x, y]: Place, yaw: number, speed: number, turning: number, radius: number): Place[] {
  if (Math.abs(speed) < 0.05) {
    if (Math.abs(turning) < 0.08) return [];
    return points((t) => [x + radius * Math.cos(yaw + turning * t), y + radius * Math.sin(yaw + turning * t)]);
  }
  if (Math.abs(turning) < 0.02) return points((t) => [x + speed * t * Math.cos(yaw), y + speed * t * Math.sin(yaw)]);
  const r = speed / turning;
  return points((t) => [
    x + r * (Math.sin(yaw + turning * t) - Math.sin(yaw)),
    y - r * (Math.cos(yaw + turning * t) - Math.cos(yaw)),
  ]);
}

const points = (at: (t: number) => Place): Place[] =>
  Array.from({ length: STEPS + 1 }, (_, i) => at((i / STEPS) * AHEAD));
