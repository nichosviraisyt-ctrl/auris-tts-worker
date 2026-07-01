# Auris TTS Worker (RunPod Serverless)

Geração de voz em PT com **Chatterbox Multilingual** + clonagem por áudio de referência.
Espelha o `modal_worker.py` da Auris (mesmo modelo e parâmetros).

## Input (event["input"])
```json
{
  "texto": "roteiro a ser falado",
  "ref_audio": "<base64 de um wav/mp3 curto da voz de referência>",
  "language": "pt"
}
```

## Output
```json
{ "mp3": "<base64 do mp3>", "srt": "<srt karaoke>", "dur": 12.34 }
```

Deploy: RunPod Serverless → New Endpoint → GitHub Repo → este repositório.
