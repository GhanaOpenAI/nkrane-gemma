"""Modal deployment of the lighter HF (transformers) backend for nkrane-gemma.

Low-traffic companion to the vLLM app in `deploy/modal_vllm.py`. Same model and
same auto-bracketing pipeline (marker model + bundled 1.39M strict protect list + spaCy
noun-position rule), but a plain HF `generate()` loop: ~10s cold start and less
VRAM, at the cost of throughput under concurrency. Use the vLLM app for
production/batch traffic.

    modal deploy deploy/modal_hf_demo.py
"""
import os

import modal

_INFERENCE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inference"
)

app = modal.App("gemma-twi-demo")

MODEL_REPO = "ghanaopenai/nkrane-gemma-twi-en"
MARKER_REPO = "ghanaopenai/nkrane-mt-marker-en"
IMAGE_BUILD_TAG = "20"
VOCAB_REV = "f21bb02ce4f9a0c3e647b2f9a07720f4548c232f"  # commit that holds the vocab files
_GITHUB_RAW = "https://raw.githubusercontent.com/GhanaOpenAI/nkrane-gemma/" + VOCAB_REV + "/inference/vocab/"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub", "torch", "transformers", "accelerate",
                 "fastapi", "uvicorn", "pydantic", "spacy==3.8.18")
    .run_commands(
        "echo build-" + IMAGE_BUILD_TAG,
        "python -m spacy download en_core_web_sm",
        # bake the model weights into the image so cold starts skip the HF downloads
        "python -c \"from huggingface_hub import snapshot_download; "
        "snapshot_download('" + MODEL_REPO + "'); "
        "snapshot_download('" + MARKER_REPO + "')\"",
    )
    # upload only the small code; the two big vocab files come from GitHub so a
    # flaky local uplink cannot break the deploy
    .add_local_dir(_INFERENCE_DIR, "/app/inference", copy=True,
                   ignore=["vocab/protect_nouns.tsv", "vocab/nouns_en.txt",
                           "__pycache__", "*.pyc"])
    .run_commands(
        "mkdir -p /app/inference/vocab",
        "python -c \"import urllib.request as u; "
        "u.urlretrieve('" + _GITHUB_RAW + "nouns_en.txt', '/app/inference/vocab/nouns_en.txt'); "
        "u.urlretrieve('" + _GITHUB_RAW + "protect_nouns.tsv', '/app/inference/vocab/protect_nouns.tsv')\"",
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
    from inference.nkrane_gemma import NkraneTranslator

    t0 = time.time()
    tr = NkraneTranslator(model_repo=MODEL_REPO, drop_tags=True).load()
    load_time = time.time() - t0
    print(f"[demo] {MODEL_REPO} ready in {load_time:.1f}s", flush=True)

    web = FastAPI(title="gemma-twi translation demo API")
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

    @web.get("/health")
    def health():
        return {"ok": True, "model": MODEL_REPO, "load_time_s": round(load_time, 1)}

    @web.post("/translate")
    def translate(body: TranslateIn):
        return tr.translate(
            body.text,
            direction=body.direction,
            drop_tags=not body.keep_brackets,
            max_new_tokens=body.max_new_tokens,
            return_info=True,
        )

    return web
