FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY alembic.ini ./
COPY backend ./backend

RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu ".[rag]"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
