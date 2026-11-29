"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { Sparkles } from "@react-three/drei";
import { Bloom, EffectComposer, Vignette } from "@react-three/postprocessing";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { DISC, FOVEA, generateVessels, toSphere } from "./vessels";

const R = 1.25;

/* ------------------------------------------------------------------ fundus globe */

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
  uniform float uTime;
  uniform vec3 uDisc;
  uniform vec3 uFovea;
  varying vec3 vNormal;
  varying vec3 vPos;
  varying vec3 vView;

  float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
  float noise(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n = mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
                  mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
    return n;
  }

  void main() {
    vec3 n = normalize(vPos);
    float front = smoothstep(0.05, 0.75, n.z);                 // fundus cap faces the camera
    float tex = noise(vPos * 6.0) * 0.6 + noise(vPos * 17.0) * 0.4;

    vec3 deep = vec3(0.10, 0.015, 0.01);
    vec3 warm = vec3(0.52, 0.15, 0.05);
    vec3 col = mix(deep, warm, front * (0.75 + 0.35 * tex));

    float dDisc = distance(n, normalize(uDisc));
    col += vec3(1.0, 0.82, 0.5) * smoothstep(0.1, 0.015, dDisc) * 2.0;   // optic disc
    col += vec3(1.0, 0.6, 0.3) * smoothstep(0.22, 0.08, dDisc) * 0.2;    // disc halo
    float dFov = distance(n, normalize(uFovea));
    col *= mix(1.0, 0.45, smoothstep(0.2, 0.0, dFov));                     // darker fovea

    col *= mix(0.08, 1.0, front);                                          // dark back of the eye
    float rim = pow(1.0 - max(dot(normalize(vNormal), vView), 0.0), 3.0);
    col += vec3(1.0, 0.35, 0.12) * rim * 0.55;                              // ember rim light
    gl_FragColor = vec4(col, 1.0);
  }
`;

function Globe() {
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: globeVertex,
        fragmentShader: globeFragment,
        uniforms: {
          uTime: { value: 0 },
          uDisc: { value: new THREE.Vector3(...toSphere(DISC[0], DISC[1], 1)) },
          uFovea: { value: new THREE.Vector3(...toSphere(FOVEA[0], FOVEA[1], 1)) },
        },
      }),
    [],
  );
  const mesh = useRef<THREE.Mesh>(null!);
  useFrame((_, dt) => {
    (mesh.current.material as THREE.ShaderMaterial).uniforms.uTime.value += dt;
  });
  return (
    <mesh ref={mesh} material={mat}>
      <sphereGeometry args={[R, 96, 96]} />
    </mesh>
  );
}

/* ------------------------------------------------------------------ vessels */

const vesselVertex = /* glsl */ `
  attribute float aT;
  attribute float aKind;
  varying float vT;
  varying float vKind;
  varying float vAlong;
  void main() {
    vT = aT;
    vKind = aKind;
    vAlong = uv.x;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const vesselFragment = /* glsl */ `
  uniform float uProgress;
  uniform float uTime;
  varying float vT;
  varying float vKind;
  void main() {
    if (vT > uProgress) discard;
    vec3 artery = vec3(1.0, 0.22, 0.10);
    vec3 vein = vec3(0.62, 0.05, 0.08);
    vec3 col = mix(artery, vein, vKind);
    float pulse = 0.5 + 0.5 * sin(vT * 38.0 - uTime * 2.6);              // light flowing outwards
    float tip = smoothstep(uProgress - 0.06, uProgress, vT);              // bright growing front
    col *= 1.3 + 0.9 * pulse * (1.0 - vKind * 0.5) + tip * 3.0;
    gl_FragColor = vec4(col, 1.0);
  }
`;

function Vessels() {
  const { geometry, material } = useMemo(() => {
    const branches = generateVessels(7, 8);
    const geos: THREE.BufferGeometry[] = [];
    for (const b of branches) {
      const pts = b.points.map(([x, y]) => new THREE.Vector3(...toSphere(x, y, R * 1.004)));
      if (pts.length < 2) continue;
      const curve = new THREE.CatmullRomCurve3(pts);
      const radius = 0.0075 * ((b.w0 + b.w1) / 2);
      const g = new THREE.TubeGeometry(curve, Math.max(4, pts.length), radius, 5, false);
      const uv = g.getAttribute("uv");
      const aT = new Float32Array(uv.count);
      const aKind = new Float32Array(uv.count).fill(b.kind);
      for (let i = 0; i < uv.count; i++) aT[i] = b.t0 + uv.getX(i) * (b.t1 - b.t0);
      g.setAttribute("aT", new THREE.BufferAttribute(aT, 1));
      g.setAttribute("aKind", new THREE.BufferAttribute(aKind, 1));
      geos.push(g);
    }
    const geometry = mergeGeometries(geos, false)!;
    geos.forEach((g) => g.dispose());
    const material = new THREE.ShaderMaterial({
      vertexShader: vesselVertex,
      fragmentShader: vesselFragment,
      uniforms: { uProgress: { value: 0 }, uTime: { value: 0 } },
      toneMapped: false,
    });
    return { geometry, material };
  }, []);

  const mesh = useRef<THREE.Mesh>(null!);
  useFrame((_, dt) => {
    const u = (mesh.current.material as THREE.ShaderMaterial).uniforms;
    u.uTime.value += dt;
    u.uProgress.value = Math.min(1.02, u.uProgress.value + dt * 0.28 * (1.1 - u.uProgress.value * 0.6)); // grow in
  });

  return <mesh ref={mesh} geometry={geometry} material={material} />;
}

/* ------------------------------------------------------------------ rig */

function Rig({ scrollRef }: { scrollRef: React.RefObject<number> }) {
  const group = useRef<THREE.Group>(null!);
  useFrame((state, dt) => {
    const { camera, pointer } = state;
    const s = scrollRef.current ?? 0; // 0..1 over the hero
    const g = group.current;
    const targetY = -0.32 + pointer.x * 0.22 + s * 1.2 + Math.sin(state.clock.elapsedTime * 0.15) * 0.06;
    const targetX = 0.05 - pointer.y * 0.15 - s * 0.3;
    g.rotation.y = THREE.MathUtils.damp(g.rotation.y, targetY, 3, dt);
    g.rotation.x = THREE.MathUtils.damp(g.rotation.x, targetX, 3, dt);
    const wide = state.size.width > 900;
    g.position.x = THREE.MathUtils.damp(g.position.x, wide ? 1.55 - s * 1.55 : 0.35, 3, dt);
    g.position.y = THREE.MathUtils.damp(g.position.y, wide ? 0 : 1.25, 3, dt);
    camera.position.z = THREE.MathUtils.damp(camera.position.z, 6 - s * 2.2, 3, dt);
    camera.lookAt(0, 0, 0);
  });
  return (
    <group ref={group}>
      <Globe />
      <Vessels />
    </group>
  );
}

export default function RetinaScene() {
  const scroll = useRef(0);
  const wrap = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(true);

  useEffect(() => {
    const onScroll = () => {
      scroll.current = Math.min(1, Math.max(0, window.scrollY / window.innerHeight));
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting), { threshold: 0 });
    if (wrap.current) io.observe(wrap.current);
    return () => {
      window.removeEventListener("scroll", onScroll);
      io.disconnect();
    };
  }, []);

  return (
    <div ref={wrap} className="absolute inset-0">
      <Canvas
        frameloop={visible ? "always" : "never"}
        dpr={[1, 1.75]}
        camera={{ position: [0, 0, 6], fov: 38 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
      >
        <color attach="background" args={["#05060a"]} />
        <Rig scrollRef={scroll} />
        <Sparkles count={140} scale={[9, 6, 4]} size={2.2} speed={0.25} opacity={0.55} color="#ff8a4c" />
        <Sparkles count={60} scale={[9, 6, 4]} size={1.4} speed={0.15} opacity={0.4} color="#6fe3ff" />
        <EffectComposer>
          <Bloom mipmapBlur intensity={1.4} luminanceThreshold={0.55} luminanceSmoothing={0.2} radius={0.7} />
          <Vignette eskil={false} offset={0.25} darkness={0.85} />
        </EffectComposer>
      </Canvas>
    </div>
  );
}
