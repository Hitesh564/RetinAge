"use client";

/**
 * The fixed, full-screen 3-D film behind the whole page. Scroll position (story.t) drives it:
 *   Eye (follows the cursor) -> dive through the pupil -> fundus, vessels grow ->
 *   vessels dissolve into 1,024 feature columns -> age dial -> bias tilt flattens ->
 *   occlusion heat on the vessels -> spiral galaxy behind the results.
 * Everything here is procedural art; the numbers on the page come from the pipeline.
 */

import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Sparkles } from "@react-three/drei";
import { Bloom, ChromaticAberration, EffectComposer, Noise, Vignette } from "@react-three/postprocessing";
import { BlendFunction } from "postprocessing";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { DISC, FOVEA, generateVessels, toSphere } from "./vessels";
import { buildParticles, N } from "./particles";
import { smooth, startStory, story } from "@/lib/story";

const R = 1.25; // fundus globe radius
const RE = 1.2; // eyeball radius

/* ================================================================== eye */

const eyeVertex = /* glsl */ `
  varying vec3 vPos;
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    vPos = position;
    vNormal = normalize(normalMatrix * normal);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vView = normalize(-mv.xyz);
    gl_Position = projectionMatrix * mv;
  }
`;

const eyeFragment = /* glsl */ `
  uniform float uTime;
  uniform float uDilate;
  uniform float uReflex;
  uniform float uFade;
  varying vec3 vPos;
  varying vec3 vNormal;
  varying vec3 vView;

  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  float fbm(vec2 p) { float v = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { v += a * noise(p); p *= 2.03; a *= 0.5; } return v; }

  void main() {
    vec3 n = normalize(vPos);
    float r = length(n.xy) * step(0.0, n.z) + step(n.z, 0.0) * 2.0;   // radial distance on the front
    float ang = atan(n.y, n.x);

    float pupil = 0.13 * uDilate;
    float iris = 0.43;

    // sclera: cool, low-key, faint red capillaries towards the edge
    float cap = fbm(vec2(ang * 6.0, r * 9.0)) ;
    vec3 sclera = mix(vec3(0.075, 0.07, 0.085), vec3(0.32, 0.05, 0.04), smoothstep(0.5, 0.9, cap) * smoothstep(0.45, 0.95, r) * 0.7);

    // iris: radial fibres, a collarette ring and a dark limbal ring
    float fib = fbm(vec2(ang * 22.0, r * 4.0 - uTime * 0.03)) * 0.65 + fbm(vec2(ang * 61.0, r * 13.0)) * 0.35;
    float u = clamp((r - pupil) / (iris - pupil), 0.0, 1.0);
    vec3 inner = vec3(1.35, 0.72, 0.26);
    vec3 outer = vec3(0.75, 0.16, 0.05);
    vec3 irisCol = mix(inner, outer, smoothstep(0.0, 0.9, u)) * (0.45 + 1.05 * fib);
    irisCol += vec3(1.0, 0.55, 0.2) * smoothstep(0.06, 0.0, abs(u - 0.32)) * 0.6 * fib;        // collarette
    irisCol *= mix(1.0, 0.15, smoothstep(0.82, 1.0, u));                                         // limbal ring

    float inIris = smoothstep(iris + 0.012, iris - 0.012, r);
    vec3 col = mix(sclera, irisCol, inIris);

    // pupil + red reflex (the glow of the retina behind it)
    float inPupil = smoothstep(pupil + 0.012, pupil - 0.006, r);
    vec3 reflex = vec3(0.9, 0.18, 0.06) * (0.05 + uReflex * 1.6) * smoothstep(pupil, 0.0, r * 0.9);
    col = mix(col, reflex, inPupil);

    // lighting: soft key from the upper left, wet cornea highlights
    vec3 N = normalize(vNormal);
    vec3 L = normalize(vec3(-0.55, 0.6, 0.65));
    float diff = 0.35 + 0.65 * max(dot(N, L), 0.0);
    col *= mix(diff, 1.0, inIris * 0.6);
    vec3 H = normalize(L + vView);
    float spec = pow(max(dot(N, H), 0.0), 1400.0) * 3.0 + pow(max(dot(N, H), 0.0), 60.0) * 0.06;
    col += vec3(1.0) * spec;
    float rim = pow(1.0 - max(dot(N, vView), 0.0), 4.0);
    col += vec3(1.0, 0.36, 0.14) * rim * 0.7 + vec3(0.43, 0.89, 1.0) * pow(rim, 6.0) * 0.25;

    gl_FragColor = vec4(col * uFade, 1.0);
  }
`;

function Eye({ group, mesh, mat }: { group: React.RefObject<THREE.Group | null>; mesh: React.RefObject<THREE.Mesh | null>; mat: THREE.ShaderMaterial }) {
  return (
    <group ref={group}>
      <mesh ref={mesh} material={mat}>
        <sphereGeometry args={[RE, 128, 128]} />
      </mesh>
    </group>
  );
}

/* ================================================================== fundus */

const globeVertex = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vPos;
  varying vec3 vView;
  void main() {
    vNormal = normalize(normalMatrix * normal);
    vPos = position;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vView = normalize(-mv.xyz);
    gl_Position = projectionMatrix * mv;
  }
`;

const globeFragment = /* glsl */ `
  uniform vec3 uDisc;
  uniform vec3 uFovea;
  uniform float uFade;
  uniform float uHeat;
  varying vec3 vNormal;
  varying vec3 vPos;
  varying vec3 vView;

  float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
  float noise(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
  }

  void main() {
    vec3 n = normalize(vPos);
    float front = smoothstep(0.05, 0.75, n.z);
    float tex = noise(vPos * 6.0) * 0.6 + noise(vPos * 17.0) * 0.4;
    vec3 col = mix(vec3(0.10, 0.015, 0.01), vec3(0.52, 0.15, 0.05), front * (0.75 + 0.35 * tex));
    float dDisc = distance(n, normalize(uDisc));
    col += vec3(1.0, 0.82, 0.5) * smoothstep(0.1, 0.015, dDisc) * 2.0;
    col += vec3(1.0, 0.6, 0.3) * smoothstep(0.22, 0.08, dDisc) * 0.2;
    float dFov = distance(n, normalize(uFovea));
    col *= mix(1.0, 0.45, smoothstep(0.2, 0.0, dFov));
    col = mix(col, col * 0.16 + vec3(1.0, 0.4, 0.1) * smoothstep(0.35, 0.0, dDisc) * 0.35, uHeat);   // occlusion heat
    col *= mix(0.08, 1.0, front);
    float rim = pow(1.0 - max(dot(normalize(vNormal), vView), 0.0), 3.0);
    col += vec3(1.0, 0.35, 0.12) * rim * 0.55;
    gl_FragColor = vec4(col * uFade, 1.0);
  }
`;

const vesselVertex = /* glsl */ `
  attribute float aT;
  attribute float aKind;
  varying float vT;
  varying float vKind;
  void main() {
    vT = aT;
    vKind = aKind;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const vesselFragment = /* glsl */ `
  uniform float uProgress;
  uniform float uTime;
  uniform float uFade;
  varying float vT;
  varying float vKind;
  void main() {
    if (vT > uProgress || uFade < 0.01) discard;
    vec3 col = mix(vec3(1.0, 0.22, 0.10), vec3(0.62, 0.05, 0.08), vKind);
    float pulse = 0.5 + 0.5 * sin(vT * 38.0 - uTime * 2.6);
    float tip = smoothstep(uProgress - 0.06, uProgress, vT);
    col *= 1.3 + 0.9 * pulse * (1.0 - vKind * 0.5) + tip * 3.0;
    gl_FragColor = vec4(col * uFade, 1.0);
  }
`;

function useFundus() {
  return useMemo(() => {
    const globe = new THREE.ShaderMaterial({
      vertexShader: globeVertex,
      fragmentShader: globeFragment,
      uniforms: {
        uDisc: { value: new THREE.Vector3(...toSphere(DISC[0], DISC[1], 1)) },
        uFovea: { value: new THREE.Vector3(...toSphere(FOVEA[0], FOVEA[1], 1)) },
        uFade: { value: 0 },
        uHeat: { value: 0 },
      },
    });
    const branches = generateVessels(7, 8);
    const geos: THREE.BufferGeometry[] = [];
    for (const b of branches) {
      const pts = b.points.map(([x, y]) => new THREE.Vector3(...toSphere(x, y, R * 1.004)));
      if (pts.length < 2) continue;
      const curve = new THREE.CatmullRomCurve3(pts);
      const g = new THREE.TubeGeometry(curve, Math.max(4, pts.length), 0.0075 * ((b.w0 + b.w1) / 2), 5, false);
      const uv = g.getAttribute("uv");
      const aT = new Float32Array(uv.count);
      for (let i = 0; i < uv.count; i++) aT[i] = b.t0 + uv.getX(i) * (b.t1 - b.t0);
      g.setAttribute("aT", new THREE.BufferAttribute(aT, 1));
      g.setAttribute("aKind", new THREE.BufferAttribute(new Float32Array(uv.count).fill(b.kind), 1));
      geos.push(g);
    }
    const vesselGeo = mergeGeometries(geos, false)!;
    geos.forEach((g) => g.dispose());
    const vessels = new THREE.ShaderMaterial({
      vertexShader: vesselVertex,
      fragmentShader: vesselFragment,
      uniforms: { uProgress: { value: 0 }, uTime: { value: 0 }, uFade: { value: 0 } },
      toneMapped: false,
    });
    return { globe, vessels, vesselGeo };
  }, []);
}

/* ================================================================== particles */

const particleVertex = /* glsl */ `
  attribute vec3 p1; attribute vec3 p2; attribute vec3 p3; attribute vec3 p4; attribute vec3 p5;
  attribute vec3 c0; attribute vec3 c1; attribute vec3 c2; attribute vec3 c3; attribute vec3 c4; attribute vec3 c5;
  attribute vec2 aMeta; // x = random, y = needle flag
  uniform float uState;
  uniform float uTime;
  uniform float uNeedle;
  uniform float uPixel;
  varying vec3 vCol;
  varying float vFlick;

  // state -> shape: 0 vessels, 1 features, 2 dial, 3 tilted, 4 flat, 5 heat (vessel shape), 6 galaxy
  vec3 shape(float s) {
    if (s < 0.5) return position;
    if (s < 1.5) { vec3 q = p1; q.y += sin(uTime * 1.2 + q.x * 2.5 + q.z * 3.0) * 0.03; return q; }
    if (s < 2.5) {
      vec3 q = p2;
      if (aMeta.y > 0.5) { float c = cos(uNeedle), si = sin(uNeedle); q.xy = vec2(c * q.x - si * q.y, si * q.x + c * q.y); }
      return q;
    }
    if (s < 3.5) return p3;
    if (s < 4.5) return p4;
    if (s < 5.5) return position;
    vec3 q = p5;
    float rad = length(q.xz);
    float a = uTime * 0.05 / (0.4 + rad * 0.25);
    float c = cos(a), si = sin(a);
    q.xz = vec2(c * q.x - si * q.z, si * q.x + c * q.z);
    return q;
  }
  vec3 colour(float s) {
    if (s < 0.5) return c0;
    if (s < 1.5) return c1;
    if (s < 2.5) return c2;
    if (s < 4.5) return c3;
    if (s < 5.5) return c4;
    return c5;
  }
  float size(float s) {
    if (s < 0.5) return 2.0;
    if (s < 1.5) return 3.2;
    if (s < 2.5) return 2.6;
    if (s < 4.5) return 2.8;
    if (s < 5.5) return 2.8;
    return 2.4;
  }

  void main() {
    float base = floor(uState);
    float f = uState - base;
    float d = aMeta.x * 0.4;
    float lf = smoothstep(d, d + 0.6, f);
    vec3 a = shape(base), b = shape(min(base + 1.0, 6.0));
    vec3 p = mix(a, b, lf);
    // swirl while in flight
    float fly = lf * (1.0 - lf) * 4.0;
    float ph = aMeta.x * 6.2831;
    p += vec3(sin(ph + uTime * 0.7), cos(ph * 1.3 + uTime * 0.6), sin(ph * 0.7 - uTime * 0.5)) * fly * 0.45;
    vCol = mix(colour(base), colour(min(base + 1.0, 6.0)), lf) * (1.0 + fly * 0.8);
    vFlick = 0.75 + 0.25 * sin(uTime * (1.5 + aMeta.x * 3.0) + ph);
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_PointSize = min(mix(size(base), size(min(base + 1.0, 6.0)), lf) * uPixel * (4.2 / -mv.z), 24.0);
    gl_Position = projectionMatrix * mv;
  }
`;

const particleFragment = /* glsl */ `
  uniform float uOpacity;
  varying vec3 vCol;
  varying float vFlick;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    float a = smoothstep(0.5, 0.05, d);
    if (a < 0.01 || uOpacity < 0.01) discard;
    gl_FragColor = vec4(vCol * 1.6 * vFlick, a * uOpacity);
  }
`;

function useParticles() {
  return useMemo(() => {
    const data = buildParticles(R);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(data.pos[0], 3));
    // shapes 1..4 and 6 (5 reuses the vessel shape)
    [1, 2, 3, 4, 6].forEach((s, j) => geo.setAttribute(`p${j + 1}`, new THREE.BufferAttribute(data.pos[s], 3)));
    // colours: 0 vessel, 1 features, 2 dial, 3 gap (3/4), 4 heat (5), 5 galaxy (6)
    [0, 1, 2, 3, 5, 6].forEach((s, j) => geo.setAttribute(`c${j}`, new THREE.BufferAttribute(data.col[s], 3)));
    const meta = new Float32Array(N * 2);
    for (let i = 0; i < N; i++) {
      meta[i * 2] = data.rand[i];
      meta[i * 2 + 1] = data.needle[i];
    }
    geo.setAttribute("aMeta", new THREE.BufferAttribute(meta, 2));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 12);
    const mat = new THREE.ShaderMaterial({
      vertexShader: particleVertex,
      fragmentShader: particleFragment,
      uniforms: { uState: { value: 0 }, uTime: { value: 0 }, uNeedle: { value: 0 }, uPixel: { value: 1 }, uOpacity: { value: 0 } },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    return { geo, mat };
  }, []);
}

/* ================================================================== director */

const lerp = THREE.MathUtils.lerp;
const uniformsOf = (o: THREE.Mesh | THREE.Points) => (o.material as THREE.ShaderMaterial).uniforms;

function Director() {
  const eyeGroup = useRef<THREE.Group>(null);
  const eyeMesh = useRef<THREE.Mesh>(null);
  const world = useRef<THREE.Group>(null);
  const globeMesh = useRef<THREE.Mesh>(null);
  const vesselMesh = useRef<THREE.Mesh>(null);
  const pts = useRef<THREE.Points>(null);
  const look = useRef({ x: 0, y: 0 });
  const { gl } = useThree();

  const eyeMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: eyeVertex,
        fragmentShader: eyeFragment,
        uniforms: { uTime: { value: 0 }, uDilate: { value: 1 }, uReflex: { value: 0 }, uFade: { value: 0 } },
      }),
    [],
  );
  const fundus = useFundus();
  const particles = useParticles();

  useEffect(() => startStory(), []);

  useFrame((state, dt) => {
    const t = story.t;
    const time = state.clock.elapsedTime;
    const wide = state.size.width > 900;
    const cam = state.camera;
    // damped pointer (the eye "looks" at the cursor)
    look.current.x = THREE.MathUtils.damp(look.current.x, story.pointerX, 4, dt);
    look.current.y = THREE.MathUtils.damp(look.current.y, story.pointerY, 4, dt);
    const px = look.current.x, py = look.current.y;

    /* ---- eye: hero + dive */
    const center = smooth(0.35, 1.25, t);
    const dive = smooth(1.05, 1.93, t);
    const eg = eyeGroup.current!;
    eg.visible = t < 1.96;
    eg.position.set(wide ? lerp(1.5, 0, center) : 0, wide ? 0 : lerp(1.15, 0, center), 0);
    eg.scale.setScalar(wide ? 1 : lerp(0.68, 1, center));
    const follow = 1 - smooth(1.1, 1.6, t);
    eg.rotation.y = (px * 0.55 + Math.sin(time * 0.4) * 0.05) * follow;
    eg.rotation.x = (-py * 0.4 + Math.cos(time * 0.33) * 0.03) * follow;
    const eu = uniformsOf(eyeMesh.current!);
    eu.uTime.value = time;
    eu.uDilate.value = 1 + 0.12 * Math.sin(time * 0.9) * (1 - dive) + dive * 1.9;
    eu.uReflex.value = smooth(1.2, 1.9, t);
    eu.uFade.value = Math.min(1, time / 1.6) * (1 - smooth(1.9, 1.96, t));

    /* ---- camera */
    if (t < 1.95) {
      cam.position.set(px * 0.12 * (1 - dive), py * 0.08 * (1 - dive), 6 - 4.88 * Math.pow(dive, 1.35));
      cam.lookAt(0, 0, 0);
    } else {
      const g = smooth(6.8, 7.6, t);
      cam.position.set(px * 0.18, py * 0.12 + g * 2.6, 6 + g * 1.2);
      cam.lookAt(0, g * -0.4, 0);
    }

    /* ---- world (fundus + particles) */
    const w = world.current!;
    const toCenter = smooth(6.6, 7.3, t);
    w.position.set(wide ? lerp(1.25, 0, toCenter) : 0, wide ? 0 : lerp(1.0, 0, toCenter), 0);
    w.scale.setScalar(wide ? 1 : lerp(0.66, 1, toCenter));
    const fundusW = Math.min(1, 1 - smooth(2.85, 3.3, t) + smooth(5.85, 6.3, t)) * (1 - smooth(6.75, 7.25, t));
    const spin = (t - 2) * 0.35;
    const ry = lerp(px * 0.12, -0.32 + px * 0.22 + spin * (1 - smooth(5.5, 6.2, t)), fundusW);
    const rx = lerp(-py * 0.08, 0.05 - py * 0.15, fundusW);
    w.rotation.y = THREE.MathUtils.damp(w.rotation.y, ry, 5, dt);
    w.rotation.x = THREE.MathUtils.damp(w.rotation.x, rx, 5, dt);

    const reveal = smooth(1.9, 2.4, t);
    const gu = uniformsOf(globeMesh.current!);
    const vu = uniformsOf(vesselMesh.current!);
    gu.uFade.value = reveal * (1 - smooth(2.85, 3.25, t)) + smooth(5.85, 6.25, t) * (1 - smooth(6.75, 7.2, t)) * 0.75;
    gu.uHeat.value = smooth(5.9, 6.3, t);
    globeMesh.current!.visible = gu.uFade.value > 0.005;
    vu.uTime.value = time;
    vu.uProgress.value = smooth(1.95, 2.6, t) * 1.05;
    vu.uFade.value = reveal * (1 - smooth(2.75, 3.05, t));
    vesselMesh.current!.visible = vu.uFade.value > 0.005;

    const pu = uniformsOf(pts.current!);
    pu.uTime.value = time;
    pu.uPixel.value = gl.getPixelRatio();
    pu.uOpacity.value = smooth(2.7, 3.0, t) * (1 - 0.35 * smooth(7.2, 7.8, t));
    pu.uState.value =
      smooth(2.9, 3.45, t) + smooth(3.9, 4.4, t) + smooth(4.9, 5.25, t) + smooth(5.35, 5.8, t) + smooth(5.9, 6.35, t) + smooth(6.85, 7.45, t);
    pu.uNeedle.value = Math.PI * 0.5 - smooth(3.95, 4.85, t) * Math.PI * 1.15;
    pts.current!.visible = pu.uOpacity.value > 0.005;
  });

  return (
    <>
      <Eye group={eyeGroup} mesh={eyeMesh} mat={eyeMat} />
      <group ref={world}>
        <mesh ref={globeMesh} material={fundus.globe}>
          <sphereGeometry args={[R, 96, 96]} />
        </mesh>
        <mesh ref={vesselMesh} geometry={fundus.vesselGeo} material={fundus.vessels} />
        <points ref={pts} geometry={particles.geo} material={particles.mat} frustumCulled={false} />
      </group>
    </>
  );
}

export default function Experience() {
  const reduced = typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  return (
    <div className="pointer-events-none fixed inset-0 z-0" aria-hidden>
      <Canvas
        dpr={[1, 1.6]}
        camera={{ position: [0, 0, 6], fov: 38, near: 0.05, far: 60 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
        frameloop={reduced ? "demand" : "always"}
      >
        <color attach="background" args={["#05060a"]} />
        <Director />
        <Sparkles count={160} scale={[11, 7, 8]} size={2.2} speed={0.25} opacity={0.5} color="#ff8a4c" />
        <Sparkles count={70} scale={[11, 7, 8]} size={1.4} speed={0.15} opacity={0.35} color="#6fe3ff" />
        <EffectComposer>
          <Bloom mipmapBlur intensity={1.35} luminanceThreshold={0.5} luminanceSmoothing={0.2} radius={0.72} />
          <ChromaticAberration blendFunction={BlendFunction.NORMAL} offset={new THREE.Vector2(0.0006, 0.0004)} radialModulation={false} modulationOffset={0} />
          <Noise opacity={0.035} />
          <Vignette eskil={false} offset={0.22} darkness={0.9} />
        </EffectComposer>
      </Canvas>
    </div>
  );
}
