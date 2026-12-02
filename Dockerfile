# CPU-only image for the synthetic figures (Figures 3 and 8) and the proof of concept.
# Build: docker build -t multi-turn-privacy-games:main .
# Run:   docker run --rm multi-turn-privacy-games:main python poc/poc.py
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /workspace

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

CMD ["bash"]
