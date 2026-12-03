"""Modal deployment of the vLLM backend for nkrane-gemma.

vLLM serves generation (paged attention + continuous batching). Auto-bracketing
is identical to the HF backend: both use `MarkerBracketingMixin`, so this app
loads the marker model (DistilBERT), the bundled 500k protect list and the
spaCy noun-position rule from the repo's `inference/` package.

    modal deploy deploy/modal_vllm.py
"""
import os

import modal

_INFERENCE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inference"
)

app = modal.App("nkrane-gemma-vllm")

MODEL_REPO = "ghanaopenai/nkrane-gemma-twi-en"
MARKER_REPO = "ghanaopenai/nkrane-mt-marker-en"
IMAGE_BUILD_TAG = "vllm-1"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.11.0",
        "torch==2.8.0",
        "transformers==4.57.1",
        "sentencepiece",
        "huggingface_hub",
        "spacy==3.8.18",
        "fastapi",
        "uvicorn",
        "pydantic",
    )
    .run_commands(
        "echo build-" + IMAGE_BUILD_TAG,
        "python -m spacy download en_core_web_sm",
        # bake the translation model and the marker model into the image so
        # cold starts skip the HF downloads
        "python -c \"from huggingface_hub import snapshot_download; "
        "snapshot_download('" + MODEL_REPO + "'); "
        "snapshot_download('" + MARKER_REPO + "')\"",
    )
    # ship the inference package, including vocab/protect_nouns.tsv (500k list)
    .add_local_dir(
        _INFERENCE_DIR, "/app/inference", copy=True,
        ignore=["__pycache__", "*.pyc"],
    )
)


@app.function(image=image, gpu="A10G", timeout=900, scaledown_window=300, min_containers=0)
@modal.asgi_app()
def serve():
    import sys
    import time

    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    sys.path.insert(0, "/app")
    from inference.vllm_translator import VllmTranslator

    t0 = time.time()
    tr = VllmTranslator(
        model_repo=MODEL_REPO,
        max_model_len=1024,
        gpu_memory_utilization=0.85,
        marker_repo=MARKER_REPO,
        drop_tags=True,
    ).load()
    load_time = time.time() - t0
    print(f"[vllm] {MODEL_REPO} ready in {load_time:.1f}s", flush=True)

    web = FastAPI(title="nkrane-gemma vLLM API")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
        return {
            "ok": True,
            "model": MODEL_REPO,
            "marker": MARKER_REPO,
            "backend": "vllm",
            "load_time_s": round(load_time, 1),
        }

    @web.post("/translate")
    def translate(body: TranslateIn):
        return tr.translate(
            body.text,
            direction=body.direction,
            drop_tags=not body.keep_brackets,
            max_new_tokens=body.max_new_tokens,
            return_info=True,
        )

    @web.post("/translate/batch")
    def translate_batch(body: BatchIn):
        return tr.translate_many(
            body.texts,
            direction=body.direction,
            drop_tags=not body.keep_brackets,
            max_new_tokens=body.max_new_tokens,
            return_info=True,
        )

    return web
