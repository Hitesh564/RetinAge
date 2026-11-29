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
* Optional env var `NEXT_PUBLIC_API_URL` = URL of the prediction backend. Without it the live demo
  shows a "being deployed" state; with it the demo `POST`s `file` + `age` to `{API}/predict`.

## Structure

```
app/            layout (fonts, smooth scroll), page (section order)
components/     Hero, Manifesto + Marquee, Pipeline, Results, Explain, Demo, Science + Footer, Nav
components/three/   RetinaScene (R3F globe + vessels + bloom), vessels.ts (procedural vessel tree)
components/pipeline/Visuals.tsx   SVG/HTML visuals for the 5 pipeline steps
lib/data.ts     typed access to data/results.json
```
The fundus imagery on the site is procedurally generated (artistic), not patient data.
