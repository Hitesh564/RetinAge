"""RetinAge prediction API (backend of the website's live demo).

    uvicorn api.app:app --port 8000                     # local
    RETINAGE_CONFIG=configs/config.yaml                 # which config / artefacts to use
    RETINAGE_ALLOWED_ORIGINS=https://<site>.vercel.app  # CORS (comma-separated; default *)

POST /predict  multipart: file (JPG/PNG fundus photo), age (18-90)  ->  JSON prediction
GET  /health   model loaded?

Uploads are processed in memory and never written to disk or logged. Research prototype: the
response is not a diagnosis.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.predictor import ImageError, Predictor, decode_image

MAX_BYTES = 15 * 1024 * 1024
DISCLAIMER = "Research prototype, not a diagnosis or a medical device."


def create_app(predictor: Predictor | None = None) -> FastAPI:
    state: dict = {"predictor": predictor}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["predictor"] is None:
            from src.common import load_config

            cfg = load_config(os.environ.get("RETINAGE_CONFIG", "configs/config.yaml"))
            state["predictor"] = Predictor.from_config(cfg)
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
        return {"status": "ok", "model_loaded": state["predictor"] is not None}

    @app.post("/predict")
    async def predict(file: Annotated[UploadFile, File()], age: Annotated[float, Form()]) -> dict:
        if not 18 <= age <= 90:
            raise HTTPException(
                422, "age must be between 18 and 90 (the range the model was trained on)"
            )
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file larger than 15 MB")
        try:
            rgb = decode_image(data)
        except ImageError as e:
            raise HTTPException(422, str(e)) from None
        t0 = time.perf_counter()
        pred = await run_in_threadpool(state["predictor"].predict, rgb, age)
        return {
            **pred.to_dict(),
            "seconds": round(time.perf_counter() - t0, 2),
            "disclaimer": DISCLAIMER,
        }

    return app


app = create_app()
