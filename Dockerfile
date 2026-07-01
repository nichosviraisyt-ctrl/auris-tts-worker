FROM python:3.11-slim

# ffmpeg (converter pra mp3) + libsndfile (soundfile) + git (deps do chatterbox)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# chatterbox-tts puxa torch/torchaudio compatíveis; runpod = SDK do serverless
RUN pip install --no-cache-dir chatterbox-tts soundfile numpy runpod

# baixa os pesos do Chatterbox Multilingual JÁ NA BUILD da imagem,
# assim o cold start não precisa baixar o modelo (só carregar na GPU)
RUN python -c "from chatterbox.mtl_tts import ChatterboxMultilingualTTS; ChatterboxMultilingualTTS.from_pretrained(device='cpu')"

COPY rp_handler.py /app/rp_handler.py

CMD ["python", "-u", "rp_handler.py"]
