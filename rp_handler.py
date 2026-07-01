"""
Auris TTS Worker (RunPod Serverless)
Chatterbox Multilingual — geração de voz em PT com clonagem por áudio de referência.
Espelha o modal_worker.py (mesmo modelo e mesmos parâmetros de estabilidade).

Input esperado (event["input"]):
  {
    "texto":     "roteiro a ser falado",        (obrigatório)
    "ref_audio": "<base64 do wav/mp3 de voz de referência>",  (obrigatório)
    "language":  "pt"                             (opcional, default "pt")
  }

Output:
  { "mp3": "<base64 do mp3 gerado>", "srt": "<srt karaoke>", "dur": <segundos> }
"""

import base64
import os
import re
import tempfile
import subprocess

import numpy as np
import runpod

# ── Modelo carregado UMA vez no cold start (gerações seguintes ficam rápidas) ──
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

MODEL = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
SR = int(getattr(MODEL, "sr", 24000))


def _fmt_ts(s: float) -> str:
    if s < 0:
        s = 0
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _montar_srt_karaoke(partes, duracoes) -> str:
    linhas = []
    idx = 0
    t = 0.0
    for texto, dur in zip(partes, duracoes):
        palavras = texto.split()
        if not palavras:
            t += dur
            continue
        pesos = [len(p) + 1 for p in palavras]
        soma = sum(pesos) or 1
        ini_frase = t
        for p, peso in zip(palavras, pesos):
            fim = ini_frase + dur * (peso / soma)
            idx += 1
            linhas.append(f"{idx}\n{_fmt_ts(ini_frase)} --> {_fmt_ts(fim)}\n{p}\n")
            ini_frase = fim
        t += dur
    return "\n".join(linhas)


def _array_para_mp3(combined, sr) -> bytes:
    import soundfile as sf
    wav_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    mp3_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name
    try:
        sf.write(wav_path, combined, int(sr), format="WAV")
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path, "-b:a", "128k", mp3_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        with open(mp3_path, "rb") as f:
            return f.read()
    finally:
        for p in (wav_path, mp3_path):
            try:
                os.unlink(p)
            except Exception:
                pass


def _gen(texto, language, ref_path):
    # mesmos parâmetros de estabilidade do Modal (cola no sotaque, reduz drift BR->PT)
    try:
        return MODEL.generate(
            texto, language_id=language, audio_prompt_path=ref_path,
            exaggeration=0.3, cfg_weight=0.7, temperature=0.6,
        )
    except TypeError:
        return MODEL.generate(texto, language_id=language, audio_prompt_path=ref_path)


def handler(event):
    inp = event.get("input", {}) or {}
    texto = (inp.get("texto") or inp.get("prompt") or "").strip()
    ref_b64 = inp.get("ref_audio") or ""
    language = inp.get("language") or "pt"

    if not texto:
        return {"error": "campo 'texto' vazio"}
    if not ref_b64:
        return {"error": "campo 'ref_audio' (base64) obrigatório"}

    ref_bytes = base64.b64decode(ref_b64)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        f.write(ref_bytes)
        ref_path = f.name

    try:
        partes = [p.strip() for p in re.split(r'(?<=[.!?])\s+', texto) if p.strip()] or [texto]
        chunks = []
        for parte in partes:
            wav = _gen(parte, language, ref_path)
            arr = wav.squeeze().detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
            chunks.append(arr.astype("float32"))
        if not chunks:
            chunks = [np.zeros(1, dtype="float32")]
        duracoes = [len(arr) / float(SR) for arr in chunks]
        combined = np.concatenate(chunks)
        mp3 = _array_para_mp3(combined, SR)
        return {
            "mp3": base64.b64encode(mp3).decode("ascii"),
            "srt": _montar_srt_karaoke(partes, duracoes),
            "dur": float(sum(duracoes)),
        }
    finally:
        try:
            os.unlink(ref_path)
        except Exception:
            pass


runpod.serverless.start({"handler": handler})
