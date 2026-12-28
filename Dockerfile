FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# build-essential dipakai sebagian wheel saat pip install, lalu dibuang lagi
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Jangan jalan sebagai root: kalau ada celah di Flask, yang bocor cuma user biasa.
RUN useradd -m -u 1001 appuser && chown -R appuser /app
USER appuser

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5001/health', timeout=4).status == 200 else 1)"

# app:app -> objek Flask di app.py. Timeout dilonggarkan karena load model saat start.
# Satu worker + 4 thread: counter Prometheus di observability.py disimpan di memori
# proses, jadi dengan -w 2 tiap worker punya set sendiri dan /metrics melaporkan
# separuh kenyataan. Counter-nya sudah pakai threading.Lock, aman untuk thread.
CMD ["gunicorn", "-w", "1", "--threads", "4", "-b", "0.0.0.0:5001", "--timeout", "120", "app:app"]
