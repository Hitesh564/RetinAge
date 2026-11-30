"""RetinAge prediction API (backend of the website's live demo).

    uvicorn api.app:app --port 8000                     # local
    RETINAGE_CONFIG=configs/config.yaml                 # which config / artefacts to use
    RETINAGE_ALLOWED_ORIGINS=https://<site>.vercel.app  # CORS (comma-separated; default *)

POST /predict        multipart: file (JPG/PNG fundus photo), age (18-90)  ->  JSON prediction
POST /analyze        multipart: file, age, sex (F/M), camera (canon/nikon/other) -> {"id": job}
GET  /analyze/{id}   the whole pipeline step by step (poll until status is done / error)
GET  /health         model loaded? AutoMorph available?

/predict works in memory only. /analyze also runs AutoMorph, which needs files: the photo is copied
to a temporary folder that is deleted when the job ends; results are kept in memory for 30 minutes.
Nothing is logged. Research prototype: the response is not a diagnosis.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.analysis import Analyzer
from api.predictor import ImageError, Predictor, decode_image

MAX_BYTES = 15 * 1024 * 1024
DISCLAIMER = "Research prototype, not a diagnosis or a medical device."


def create_app(predictor: Predictor | None = None, analyzer: Analyzer | None = None) -> FastAPI:
    state: dict = {"predictor": predictor, "analyzer": analyzer}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["predictor"] is None:
            from src.common import load_config

            cfg = load_config(os.environ.get("RETINAGE_CONFIG", "configs/config.yaml"))
            state["predictor"] = Predictor.from_config(cfg)
            state["analyzer"] = Analyzer(cfg, state["predictor"])
        yield

    app = FastAPI(title="RetinAge API", version="1.0", lifespan=lifespan)
    origins = [
        o.strip() for o in os.environ.get("RETINAGE_ALLOWED_ORIGINS", "*").split(",") if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"]
    )

    @app.get("/health")
    def health() -> dict:
        a = state["analyzer"]
        return {"status": "ok", "model_loaded": state["predictor"] is not None,
                "analysis": a is not None, "automorph": bool(a and a.automorph)}  # fmt: skip

    async def _read(file: UploadFile, age: float):
        if not 18 <= age <= 90:
            raise HTTPException(
                422, "age must be between 18 and 90 (the range the model was trained on)"
            )
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file larger than 15 MB")
        try:
            return decode_image(data)
        except ImageError as e:
            raise HTTPException(422, str(e)) from None

    @app.post("/analyze")
    async def analyze(file: Annotated[UploadFile, File()], age: Annotated[float, Form()],
                      sex: Annotated[str, Form()] = "F", camera: Annotated[str, Form()] = "other") -> dict:  # fmt: skip
        if state["analyzer"] is None:
            raise HTTPException(503, "step-by-step analysis is not available on this server")
        if sex not in ("F", "M"):
            raise HTTPException(422, "sex must be F or M")
        rgb = await _read(file, age)
        job = state["analyzer"].submit(rgb, age, sex, camera)
        return state["analyzer"].get(job.id)

    @app.get("/analyze/{job_id}")
    def analysis(job_id: str) -> dict:
        res = state["analyzer"].get(job_id) if state["analyzer"] else None
        if res is None:
            raise HTTPException(404, "unknown or expired analysis")
        return res

    @app.post("/predict")
    async def predict(file: Annotated[UploadFile, File()], age: Annotated[float, Form()]) -> dict:
        rgb = await _read(file, age)
        t0 = time.perf_counter()
        pred = await run_in_threadpool(state["predictor"].predict, rgb, age)
        return {
            **pred.to_dict(),
            "seconds": round(time.perf_counter() - t0, 2),
            "disclaimer": DISCLAIMER,
        }

    return app


app = create_app()
