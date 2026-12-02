FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# pin scikit-learn / lightgbm / pandas / numpy / scipy in requirements-serve.txt to the versions used for training:
# the exported TF-IDF vectorizer is a pickle and is only guaranteed to load with the same scikit-learn version
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
COPY serve ./serve
# produced by `python -m src.train_final` (git-ignored, so build the image after training)
COPY artifacts/serving ./artifacts/serving

ENV NESHAN_ARTIFACTS=/app/artifacts/serving
EXPOSE 8000
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
