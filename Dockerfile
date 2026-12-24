FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch==2.16.0 --index-url $TORCH_INDEX
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .
RUN useradd --create-home app && chown app /app
USER app
CMD ["uvicorn", "fedderm.server:app", "--host", "0.0.0.0", "--port", "8000"]
