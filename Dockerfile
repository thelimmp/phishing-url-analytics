FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --shell /bin/bash appuser

COPY .streamlit ./.streamlit
COPY 01_datos ./01_datos
COPY 03_modelos ./03_modelos
COPY 04_dashboard ./04_dashboard
COPY 05_figuras ./05_figuras
COPY src ./src

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

CMD ["streamlit", "run", "04_dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
