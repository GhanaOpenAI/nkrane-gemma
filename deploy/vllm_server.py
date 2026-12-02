"""Standalone vLLM production server for nkrane-gemma models.

OpenAI-compatible endpoints plus our translation endpoints, backed by vLLM's
engine. Run directly, or use as the reference for your own deployment.

    pip install -r requirements-vllm.txt
    python deploy/vllm_server.py --model ghanaopenai/nkrane-gemma-twi-en --port 8000

Endpoints
    GET  /health
    GET  /v1/models                     (OpenAI compatible)
    POST /v1/chat/completions           (OpenAI compatible)
    POST /translate                     {text, direction, keep_brackets}
    POST /translate/batch               {texts, direction, keep_brackets}
"""
import argparse
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fastapi import FastAPI
from pydantic import BaseModel

from inference.vllm_translator import DIRECTIONS, VllmTranslator


def build_app(model_repo: str, max_model_len: int = 1024) -> FastAPI:
    app = FastAPI(title="nkrane-gemma vLLM server")

    translator: Dict[str, VllmTranslator] = {}

    @app.on_event("startup")
    def _load():
        translator["t"] = VllmTranslator(
            model_repo=model_repo, max_model_len=max_model_len).load()

    class TranslateIn(BaseModel):
        text: str
        direction: str = "en2tw"
        keep_brackets: bool = False
        max_new_tokens: int = 192

    class BatchIn(BaseModel):
        texts: List[str]
        direction: str = "en2tw"
        keep_brackets: bool = False
        max_new_tokens: int = 192

    @app.get("/health")
    def health():
        return {"ok": "t" in translator, "model": model_repo, "backend": "vllm"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_repo, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict):
        import uuid
        t = translator["t"]
        messages = body.get("messages", [])
        text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        out = t.translate(
            text,
            direction=body.get("direction", "en2tw"),
            drop_tags=not body.get("keep_brackets", False),
            max_new_tokens=body.get("max_tokens", 192),
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "model": body.get("model", model_repo),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": out},
                "finish_reason": "stop",
            }],
        }

    @app.post("/translate")
    def translate(body: TranslateIn):
        return translator["t"].translate(
            body.text, direction=body.direction,
            drop_tags=not body.keep_brackets,
            max_new_tokens=body.max_new_tokens,
            return_info=True,
        )

    @app.post("/translate/batch")
    def translate_batch(body: BatchIn):
        res = translator["t"].translate_many(
            body.texts, direction=body.direction,
            max_new_tokens=body.max_new_tokens,
            drop_tags=not body.keep_brackets,
            return_info=True,
        )
        return {"translations": res["translations"],
                "auto_bracketed": res["auto_bracketed"],
                "raw": res["raw"]}

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="nkrane-gemma vLLM production server")
    ap.add_argument("--model", default="ghanaopenai/nkrane-gemma-twi-en")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=1024)
    a = ap.parse_args()

    import uvicorn
    uvicorn.run(build_app(a.model, a.max_model_len), host=a.host, port=a.port)