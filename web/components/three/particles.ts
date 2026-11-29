/**
 * Target shapes for the morphing particle system (artistic visualisation, not data).
 *
 * One cloud of N particles takes seven shapes in turn as the page scrolls:
 *   0 vessels   - the particles sit on the retinal vessel tree
 *   1 features  - 32 x 32 = 1,024 columns, the RETFound embedding as a 3-D landscape
 *   2 dial      - an age dial with ticks and a needle
 *   3 tilted    - predicted gap vs age, with the regression-to-the-mean tilt
 *   4 flat      - the same points after bias correction
 *   5 heat      - back on the vessels, coloured by an occlusion-style heat value
 *   6 galaxy    - a slow spiral that sits behind the results
 */

import { DISC, generateVessels, toSphere } from "./vessels";

export const N = 1024 * 8;
export const STATES = 7;

function rng(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const ARTERY = [1.0, 0.24, 0.1];
const VEIN = [0.55, 0.05, 0.07];
const ICE = [0.43, 0.89, 1.0];
const EMBER = [1.0, 0.35, 0.12];
const AMBER = [1.0, 0.71, 0.28];
const DEEP = [0.22, 0.04, 0.05];

function mix(a: number[], b: number[], u: number) {
  return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
}

export interface ParticleData {
  pos: Float32Array[]; // STATES arrays of N * 3
  col: Float32Array[]; // STATES arrays of N * 3
  rand: Float32Array; // N, stagger + flicker
  needle: Float32Array; // N, 1 for the dial needle
}

export function buildParticles(radius: number): ParticleData {
  const r = rng(11);
  const pos = Array.from({ length: STATES }, () => new Float32Array(N * 3));
  const col = Array.from({ length: STATES }, () => new Float32Array(N * 3));
  const rand = new Float32Array(N);
  const needle = new Float32Array(N);
  const gauss = () => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(2 * Math.PI * r());
  const set = (s: number, i: number, p: number[], c: number[]) => {
    pos[s].set(p, i * 3);
    col[s].set(c, i * 3);
  };

  // ---- vessels: sample along branches, weighted by length x calibre
  const branches = generateVessels(7, 8);
  const segs: { a: [number, number]; b: [number, number]; w: number; kind: number; len: number }[] = [];
  for (const br of branches) {
    for (let j = 0; j + 1 < br.points.length; j++) {
      const a = br.points[j], b = br.points[j + 1];
      const u = j / Math.max(1, br.points.length - 1);
      const w = br.w0 + (br.w1 - br.w0) * u;
      segs.push({ a, b, w, kind: br.kind, len: Math.hypot(b[0] - a[0], b[1] - a[1]) * (0.35 + w) });
    }
  }
  const cum: number[] = [];
  let total = 0;
  for (const s of segs) cum.push((total += s.len));
  const pick = (x: number) => {
    let lo = 0, hi = cum.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cum[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    return segs[lo];
  };

  const cells = 32, k = N / (cells * cells);
  const heights = new Float32Array(cells * cells);
  for (let c = 0; c < heights.length; c++) {
    const cx = (c % cells) / cells, cy = Math.floor(c / cells) / cells;
    // smooth-ish landscape so neighbouring features look related
    heights[c] = 0.5 + 0.25 * Math.sin(cx * 9 + cy * 4) * Math.cos(cy * 7 - cx * 3) + 0.25 * r();
  }

  for (let i = 0; i < N; i++) {
    rand[i] = r();

    // 0 / 5: vessels
    const s = pick(r() * total);
    const u = r();
    const jitter = 0.006 * (0.5 + s.w);
    const x = s.a[0] + (s.b[0] - s.a[0]) * u + gauss() * jitter;
    const y = s.a[1] + (s.b[1] - s.a[1]) * u + gauss() * jitter;
    const p = toSphere(x, y, radius * 1.012);
    const vc = s.kind === 0 ? ARTERY : VEIN;
    set(0, i, p, vc);
    const dDisc = Math.hypot(x - DISC[0], y - DISC[1]);
    const heat = Math.min(1, Math.max(0, 0.95 - dDisc * 1.1 + (s.w - 0.5) * 0.5 + (r() - 0.5) * 0.25));
    set(5, i, p, heat > 0.55 ? mix(AMBER, EMBER, (1 - heat) * 2) : mix(DEEP, ICE, heat * 0.55));

    // 1: feature columns
    const cell = Math.floor(i / k);
    const gx = ((cell % cells) + 0.5) / cells - 0.5;
    const gz = (Math.floor(cell / cells) + 0.5) / cells - 0.5;
    const h = heights[cell];
    const within = (i % k) / (k - 1);
    const size = 2.3;
    const lx = gx * size + (r() - 0.5) * 0.03, lz = gz * size + (r() - 0.5) * 0.03;
    const ly = within * h * 0.9 - 0.45;
    const tilt = 0.62; // tip the landscape towards the camera
    const fy = ly * Math.cos(tilt) - lz * Math.sin(tilt);
    const fz = ly * Math.sin(tilt) + lz * Math.cos(tilt);
    set(1, i, [lx, fy - 0.1, fz], mix(ICE, EMBER, Math.min(1, h * within * 1.3)));

    // 2: dial
    const roll = r();
    if (roll < 0.62) {
      const a = r() * Math.PI * 2;
      const rr = 1.45 + gauss() * 0.018;
      set(2, i, [Math.cos(a) * rr, Math.sin(a) * rr, gauss() * 0.02], mix(EMBER, AMBER, 0.5 + 0.5 * Math.sin(a)));
    } else if (roll < 0.8) {
      const tick = Math.floor(r() * 72);
      const a = (tick / 72) * Math.PI * 2;
      const rr = 1.22 - r() * (tick % 6 === 0 ? 0.16 : 0.07);
      set(2, i, [Math.cos(a) * rr, Math.sin(a) * rr, 0], tick % 6 === 0 ? AMBER : [0.45, 0.42, 0.48]);
    } else if (roll < 0.9) {
      needle[i] = 1;
      const l = r() * 1.15;
      set(2, i, [l, gauss() * 0.008 * (1.2 - l), 0], mix(AMBER, [1, 1, 1], l / 1.15));
    } else {
      const a = r() * Math.PI * 2;
      const rr = 0.06 + r() * 0.95;
      set(2, i, [Math.cos(a) * rr, Math.sin(a) * rr, -0.2 - r() * 0.4], [0.12, 0.08, 0.1]);
    }

    // 3 / 4: gap vs age, tilted then corrected
    const age = (r() - 0.5) * 2.7;
    const noise = gauss() * 0.22;
    const z = gauss() * 0.05;
    const disease = r() < 0.18;
    const lift = disease ? 0.22 : 0;
    const gapCol = disease ? EMBER : mix(ICE, [0.9, 0.9, 0.95], 0.35 + r() * 0.3);
    set(3, i, [age, -0.5 * age + noise * 0.8 + lift, z], gapCol);
    set(4, i, [age, noise * 0.8 + lift, z], gapCol);

    // 6: galaxy
    const arm = Math.floor(r() * 3);
    const rad = Math.pow(r(), 0.6) * 6.5 + 0.4;
    const ang = arm * ((Math.PI * 2) / 3) + rad * 0.55 + gauss() * 0.28;
    const gy = gauss() * 0.12 * (1.4 - rad / 7);
    const gc = r() < 0.12 ? ICE : mix(EMBER, AMBER, r());
    set(6, i, [Math.cos(ang) * rad, gy, Math.sin(ang) * rad], mix(gc, [0.05, 0.05, 0.08], Math.min(0.75, rad / 9)));
  }
  return { pos, col, rand, needle };
}
