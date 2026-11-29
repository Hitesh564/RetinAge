/**
 * Procedural retinal vessel tree (artistic, not data).
 *
 * Arteries and veins leave the optic disc in four arcades (superior/inferior x temporal/nasal),
 * curve around the fovea and bifurcate with shrinking calibre, like a real fundus. Output is in
 * 2-D fundus coordinates (unit disc); `toSphere` maps it onto the front cap of a sphere.
 */

export type Kind = 0 | 1; // 0 = artery, 1 = vein

export interface Branch {
  points: [number, number][];
  w0: number; // calibre at start (relative)
  w1: number; // calibre at end
  t0: number; // normalised path distance from the disc at start (0..1) - drives the grow-in reveal
  t1: number;
  kind: Kind;
}

export const DISC: [number, number] = [-0.36, 0.03];
export const FOVEA: [number, number] = [0.14, -0.02];

function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Grow {
  pos: [number, number];
  angle: number;
  width: number;
  dist: number;
  depth: number;
  curl: number;
  kind: Kind;
}

export function generateVessels(seed = 7, maxDepth = 8): Branch[] {
  const rnd = mulberry32(seed);
  const raw: (Omit<Branch, "t0" | "t1"> & { d0: number; d1: number })[] = [];
  const stack: Grow[] = [];

  // four arcades per vessel type: [initial angle, curl (radians per unit length)]
  const arcades: [number, number][] = [
    [0.75, -1.15], // superotemporal: up-right, curling down around the fovea
    [-0.75, 1.15], // inferotemporal
    [2.2, 0.35], // superonasal
    [-2.2, -0.35], // inferonasal
  ];
  for (const kind of [0, 1] as Kind[]) {
    for (const [a, curl] of arcades) {
      const off = kind === 0 ? 0.07 : -0.07; // arteries and veins run side by side
      stack.push({
        pos: [DISC[0] + Math.cos(a) * 0.035, DISC[1] + Math.sin(a) * 0.035],
        angle: a + off,
        width: kind === 0 ? 1.0 : 1.3,
        dist: 0,
        depth: 0,
        curl,
        kind,
      });
    }
  }

  while (stack.length) {
    const g = stack.pop()!;
    const steps = 14;
    const length = (g.depth < 2 ? 0.3 + rnd() * 0.12 : 0.17 + rnd() * 0.12) * Math.pow(0.9, g.depth);
    const pts: [number, number][] = [[...g.pos]];
    let [x, y] = g.pos;
    let angle = g.angle;
    const step = length / steps;
    let dist = g.dist;
    let out = false;
    for (let i = 0; i < steps; i++) {
      angle += g.curl * step * (g.depth < 3 ? 1 : 0.4) + (rnd() - 0.5) * 0.18;
      // keep vessels out of the foveal avascular zone
      const fx = x - FOVEA[0], fy = y - FOVEA[1];
      const fd = Math.hypot(fx, fy);
      if (fd < 0.09) {
        out = true; // never cross the foveal avascular zone
        break;
      }
      if (fd < 0.22) {
        // steer away from the fovea (towards the outward direction)
        const away = Math.atan2(fy, fx);
        angle += Math.atan2(Math.sin(away - angle), Math.cos(away - angle)) * 0.25;
      }
      x += Math.cos(angle) * step;
      y += Math.sin(angle) * step;
      dist += step;
      pts.push([x, y]);
      if (Math.hypot(x, y) > 0.97) {
        out = true;
        break;
      }
    }
    const wEnd = g.width * 0.92;
    raw.push({ points: pts, w0: g.width, w1: wEnd, kind: g.kind, d0: g.dist, d1: dist });
    if (out || g.depth >= maxDepth || g.width < 0.12) continue;

    // bifurcation: one larger, one smaller daughter, splitting to either side
    const split = 0.32 + rnd() * 0.35;
    const side = rnd() < 0.5 ? 1 : -1;
    const base = { pos: [x, y] as [number, number], dist, depth: g.depth + 1, kind: g.kind };
    stack.push({ ...base, angle: angle + side * split * 0.45, width: wEnd * 0.8, curl: g.curl * 0.8 });
    stack.push({ ...base, angle: angle - side * split, width: wEnd * 0.6, curl: (rnd() - 0.5) * 1.5 });
    // occasional small side branch from the middle of the segment
    if (g.depth < 4 && rnd() < 0.55) {
      const mid = pts[Math.floor(pts.length / 2)];
      stack.push({ ...base, pos: [...mid] as [number, number], angle: angle + (rnd() < 0.5 ? 1.2 : -1.2),
        width: wEnd * 0.45, curl: (rnd() - 0.5) * 2, dist: g.dist + (dist - g.dist) / 2 }); // prettier-ignore
    }
  }

  const maxD = Math.max(...raw.map((b) => b.d1));
  return raw.map(({ d0, d1, ...b }) => ({ ...b, t0: d0 / maxD, t1: d1 / maxD }));
}

/** Azimuthal map of the unit fundus disc onto the front cap (+z) of a sphere of radius r. */
export function toSphere(x: number, y: number, r: number, cap = 1.15): [number, number, number] {
  const rho = Math.min(Math.hypot(x, y), 1);
  const phi = Math.atan2(y, x);
  const theta = rho * cap;
  return [r * Math.sin(theta) * Math.cos(phi), r * Math.sin(theta) * Math.sin(phi), r * Math.cos(theta)];
}
