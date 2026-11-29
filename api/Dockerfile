# RetinAge API container (e.g. a Hugging Face Docker Space; port 7860).
# Build from the repository root:  docker build -f api/Dockerfile -t retinage-api .
# Needs at run time: HF_TOKEN (access to the gated RETFound weights) and the two small artefacts
# outputs/models/ridge_age_model.joblib + outputs/tables/bias_correction.json (see api/README.md).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-api.txt
COPY src ./src
COPY api ./api
COPY configs ./configs
COPY outputs/models/ridge_age_model.joblib ./outputs/models/
COPY outputs/tables/bias_correction.json ./outputs/tables/
ENV RETINAGE_CONFIG=configs/config.yaml PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "7860"]
