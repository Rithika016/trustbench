FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY docs ./docs

RUN pip install --no-cache-dir -e .

EXPOSE 8010

CMD ["uvicorn", "trustbench.api.main:app", "--host", "0.0.0.0", "--port", "8010"]
