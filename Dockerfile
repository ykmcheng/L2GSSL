FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

WORKDIR /app

COPY requirements.txt .
COPY setup.py .
COPY environment.yaml .
COPY README.md .

COPY data ./data
COPY baselines ./baselines
COPY mst ./mst
COPY hybrid_vit ./hybrid_vit
COPY scripts ./scripts

RUN pip install --no-cache-dir -r requirements.txt

RUN pip install --no-cache-dir -e .
