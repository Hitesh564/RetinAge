# RetinAge website

Product site for the Retinal Age Gap project: Next.js 16 (App Router), Tailwind 4, React Three Fiber
(3D retina), Motion (scroll animation), Lenis (smooth scroll). Fully static; deploys on Vercel.

## Run locally

```bash
cd web
npm install
npm run dev        # http://localhost:3000
```

## Where the numbers come from

`data/results.json` is written by the pipeline, never by hand:

```bash
# from the project root, after any stage finishes
python -m src.report.export_web_data
```

It contains only aggregate results (no images, no per-patient rows; BRSET's licence forbids sharing
those). Anything not computed yet is `null` and the site shows it as "computing". Re-export, commit
and redeploy to update the site.

## Deploy (Vercel)

* Import the repository in Vercel and set **Root Directory = `web`** (framework: Next.js, defaults).
* Live demo backend: `NEXT_PUBLIC_API_URL` = URL of the API (`api/`). When the site itself runs on
  localhost it uses `http://127.0.0.1:8000` automatically. The demo `POST`s the photo, age, sex and
  camera to `{API}/analyze` and polls `{API}/analyze/<id>`; each of the 13 pipeline steps appears
  as it finishes (`components/demo/`). Without a reachable API the demo says the model is offline.

## Structure

```
app/            layout (fonts, smooth scroll), page (section order)
lib/story.ts    scroll "director": page scroll -> one story time t (one act per [data-act] section)
lib/data.ts     typed access to data/results.json
components/three/Experience.tsx   fixed full-screen 3-D film driven by t:
                eye (follows the cursor) -> dive through the pupil -> fundus, vessels grow ->
                8,192 particles morph into 1,024 feature columns -> age dial -> bias tilt that
                flattens -> occlusion heat on the vessels -> galaxy behind the results
components/three/particles.ts     target shapes for the particle morphs; vessels.ts: vessel tree
components/     Hero, Manifesto (dive), Story (5 pipeline acts), Results, Explain, Demo (+ demo/: step views), Science,
                Hud (act + timecode + chapter rail), Preloader, Cursor, Tilt (3-D cards), Nav
```
The fundus imagery on the site is procedurally generated (artistic), not patient data.
