/* eslint-disable @typescript-eslint/no-explicit-any */
export type StepStatus = "pending" | "running" | "done" | "error" | "skipped";

export interface Step {
  key: string;
  title: string;
  phase: "A" | "B";
  status: StepStatus;
  seconds: number | null;
  images: Record<string, string>;
  data: Record<string, any>;
}

export interface Job {
  id: string;
  status: "queued" | "running" | "done" | "error";
  error: string | null;
  queue_position: number;
  elapsed: number;
  steps: Step[];
  disclaimer: string;
}

/** What each step does, in plain words (shown next to its output). */
export const INFO: Record<string, { act: string; body: string; eta: number }> = {
  input: { act: "Branch A · Capture", eta: 1, body: "A quick check that the photo is usable: resolution, how much of the frame is retina, exposure and focus. (In the study, image quality came from the datasets' own expert grades.)" },
  preprocess: { act: "Branch A · Capture", eta: 1, body: "The black border is cropped and the retina is letterboxed to 224 × 224 px, exactly like every training photo. RETFound then cuts it into 14 × 14 = 196 patches of 16 px." },
  encode: { act: "Branch A · Encode", eta: 4, body: "Frozen RETFound, a Vision Transformer pre-trained on 1.6 million retinal images, turns the 196 patches into one fingerprint of 1,024 numbers (averaged with the mirror image). Each square below is one of those numbers." },
  estimate: { act: "Branch A · Estimate", eta: 1, body: "A ridge regression trained on healthy eyes weighs the 1,024 numbers. Their weighted sum plus a constant is the raw predicted age. Orange squares push the age up, blue squares pull it down." },
  correct: { act: "Branch A · Correct", eta: 1, body: "Every age model drifts towards the average age: young eyes look a bit older, old eyes a bit younger. That drift, fitted on healthy validation eyes, is removed. What is left is the bias-corrected retinal age gap." },
  automorph: { act: "Branch B · Segment", eta: 15, body: "Branch B starts. AutoMorph, an independent open-source pipeline, finds the circular retina, crops it and standardises it. It never sees the age prediction." },
  occlusion: { act: "Explain · Where", eta: 40, body: "Patches of the retina are blurred one at a time and the change in predicted age is recorded (7 × 7 grid here for speed; the study used 13 × 13). Orange = this region makes the eye look older, blue = younger." },
  vessels: { act: "Branch B · Segment", eta: 55, body: "AutoMorph's segmentation network marks every vessel pixel." },
  artery_vein: { act: "Branch B · Segment", eta: 50, body: "A second network labels each vessel pixel as artery (orange) or vein (blue)." },
  disc: { act: "Branch B · Segment", eta: 42, body: "A third set of networks finds the optic disc (amber outline) and cup (blue outline). Vessel widths around the disc (CRAE, CRVE, AVR) can only be measured when the disc is found." },
  biomarkers: { act: "Branch B · Measure", eta: 40, body: "Twelve vessel measurements (density, branching complexity, widths, tortuosity) are compared with healthy eyes of the same age, sex and camera. The result is a z-score; |z| > 2 is unusual." },
  explain: { act: "Explain · Why", eta: 2, body: "Each z-score × its coefficient from the study's linear model (years of gap per 1 SD) shows which vessel features go with this eye's gap. Associations, not causes. The occlusion map is also laid over the vessel mask." },
  report: { act: "Report", eta: 1, body: "Everything above on one page." },
};

export const totalEta = Object.values(INFO).reduce((a, b) => a + b.eta, 0);
