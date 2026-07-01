"""
Auris Kokoro TTS Worker (RunPod Serverless)
Vozes PRONTAS em PT-BR (sem clonagem). Espelha o tts_kokoro do modal_worker.py.

Input (event["input"]):
  {
    "texto":     "roteiro a ser falado",   (obrigatorio)
    "voice_id":  "pm_alex",                 (opcional; PT-BR: pm_alex, pf_dora, pm_santa)
    "velocidade": 1.0                        (opcional)
  }

Output: { "mp3": "<base64>", "dur": <segundos> }
"""
import base64
import io
import os
import subprocess
import tempfile

import numpy as np
import runpod

# monkey-patch phonemizer (mesma coisa do Modal)
try:
    from phonemizer.backend.espeak.espeak import EspeakWrapper
    if not hasattr(EspeakWrapper, "set_data_path"):
        EspeakWrapper.set_data_path = classmethod(lambda cls, path: None)
except Exception:
    pass

from kokoro import KPipeline

_LANG_MAP = {
    "a": "a", "b": "b", "e": "e", "f": "f", "h": "h",
    "i": "i", "j": "j", "p": "p", "z": "z",
}

# um pipeline por idioma (cacheia entre requests do worker quente)
_PIPELINES = {}


def _device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


_DEVICE = _device()


def _get_pipeline(lang):
    if lang not in _PIPELINES:
        try:
            _PIPELINES[lang] = KPipeline(lang_code=lang, device=_DEVICE)
        except TypeError:
            # versão sem param device: cria e tenta mover o modelo pra GPU
            pipe = KPipeline(lang_code=lang)
            try:
                if _DEVICE == "cuda" and getattr(pipe, "model", None) is not None:
                    pipe.model = pipe.model.to("cuda")
            except Exception:
                pass
            _PIPELINES[lang] = pipe
    return _PIPELINES[lang]


def _wav_to_mp3(combined, sr) -> bytes:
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


def handler(event):
    inp = event.get("input", {}) or {}
    texto = (inp.get("texto") or inp.get("prompt") or "").strip()
    voice_id = inp.get("voice_id") or "pm_alex"
    velocidade = float(inp.get("velocidade") or 1.0)

    if not texto:
        return {"error": "campo 'texto' vazio"}

    lang = _LANG_MAP.get(voice_id[0], "a")
    pipeline = _get_pipeline(lang)

    chunks = []
    for _, _, audio in pipeline(texto, voice=voice_id, speed=velocidade, split_pattern=r"\n+"):
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        chunks.append(arr.astype("float32"))

    if not chunks:
        return {"error": "nenhum audio gerado"}

    sr = 24000
    combined = np.concatenate(chunks)
    mp3 = _wav_to_mp3(combined, sr)
    return {
        "mp3": base64.b64encode(mp3).decode("ascii"),
        "dur": float(len(combined) / sr),
    }


runpod.serverless.start({"handler": handler})
