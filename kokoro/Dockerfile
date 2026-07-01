FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

# espeak-ng (fonemizacao PT) + libsndfile (soundfile) + ffmpeg (mp3)
RUN apt-get update && \
    apt-get install -y --no-install-recommends espeak-ng libsndfile1 ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir "kokoro>=0.9.4" "misaki[en]" soundfile "phonemizer==3.2.1" numpy runpod

# baixa os pesos do Kokoro na build (cold start so carrega)
RUN python -c "from kokoro import KPipeline; KPipeline(lang_code='p')" || true

# build context = raiz do repo; handler esta em kokoro/
COPY kokoro/rp_handler.py /app/rp_handler.py

CMD ["python", "-u", "rp_handler.py"]
