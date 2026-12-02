"""Reference Modal deployment using the vLLM backend.

Use this instead of the HF backend when you want paged attention and batched
serving. Everything else (endpoints, auto-bracketing, bracket policy) is the
same as the HF version in inference/nkrane_gemma.py.

    modal deploy deploy/modal_vllm.py
"""
import os
import sys

import modal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.nkrane_gemma import DIRECTIONS  # noqa: E402

app = modal.App("nkrane-gemma-vllm")

MODEL_REPO = "ghanaopenai/nkrane-gemma-twi-en"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.31.0", "fastapi", "uvicorn", "pydantic",
                 "transformers", "spacy==3.8.18", "torch")
    .run_commands(
        "python -m spacy download en_core_web_sm",
        # bake model weights into the image so cold starts skip the HF download
        "python -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('{MODEL_REPO}')\"",
    )
)


@app.cls(image=image, gpu="A10G", timeout=900, scaledown_window=300, min_containers=0)
@modal.asgi_app()
def serve():
    import time

    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    from inference.vllm_translator import VllmTranslator

    t0 = time.time()
    tr = VllmTranslator(model_repo=MODEL_REPO, max_model_len=1024).load()
    load_time = time.time() - t0

    web = FastAPI(title="nkrane-gemma vLLM API")
    web.add_middleware(CORSMiddleware, allow_origins=["*"],
                       allow_methods=["*"], allow_headers=["*"])

    class TranslateIn(BaseModel):
        text: str
        direction: str = "en2tw"
        keep_brackets: bool = False
        max_new_tokens: int = 192

    class BatchIn(BaseModel):
        texts: list
        direction: str = "en2tw"
        keep_brackets: bool = False
        max_new_tokens: int = 192

    @web.get("/health")
    def health():
        return {"ok": True, "model": MODEL_REPO, "backend": "vllm",
                "load_time_s": round(load_time, 1)}

    @web.post("/translate")
    def translate(body: TranslateIn):
        return tr.translate(
            body.text, direction=body.direction,
            drop_tags=not body.keep_brackets,
            max_new_tokens=body.max_new_tokens, return_info=True)

    @web.post("/translate/batch")
    def translate_batch(body: BatchIn):
        res = tr.translate_many(
            body.texts, direction=body.direction,
            max_new_tokens=body.max_new_tokens,
            drop_tags=not body.keep_brackets, return_info=True)
        return res

    return web