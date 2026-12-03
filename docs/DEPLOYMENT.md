# Production deployment

Two backends ship in this repo. They expose the **same** endpoints, the same
auto-bracketing, and the same bracket policy — only the inference engine differs.

| Backend | Module | When to use |
|---|---|---|
| HF (default) | `inference/nkrane_gemma.py` | Simple, one request at a time, demos |
| **vLLM** | `inference/vllm_translator.py` | **Production** — paged attention, continuous batching, high throughput |

---

## Option 1 — vLLM standalone server (recommended for production)

```bash
pip install -r requirements-vllm.txt

python deploy/vllm_server.py \
  --model ghanaopenai/nkrane-gemma-twi-en \
  --port 8000
```

Exposes both our endpoints and an OpenAI-compatible surface.

```bash
# our endpoint
curl localhost:8000/translate -H 'Content-Type: application/json' -d '{
  "text": "The statutory instrument was gazetted yesterday.",
  "direction": "en2tw",
  "keep_brackets": false
}'

# OpenAI-compatible
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Translate to Twi: God so loved the world."}]
}'
```

Client code:

```python
from inference.vllm_translator import VllmTranslator

tr = VllmTranslator(model_repo="ghanaopenai/nkrane-gemma-twi-en").load()

# single
tr.translate("God so loved the world.", direction="en2tw")

# batch — one engine call, much cheaper than N round trips
tr.translate_many(["text one.", "text two.", "text three."], direction="en2tw")
```

### Using it in your own app

`VllmTranslator` is a drop-in for `NkraneTranslator`:

```python
# from inference.nkrane_gemma import NkraneTranslator      # HF backend
from inference.vllm_translator import VllmTranslator as NkraneTranslator
```

---

## Option 2 — vLLM on Modal (serverless)

```bash
pip install modal
modal token new

modal deploy deploy/modal_vllm.py
```

Scales to zero after 5 minutes idle, so you are not billed while nobody is
using it. Same endpoints as the standalone server.

---

## GPU sizing

| Model | Size | VRAM needed (weights + KV cache) |
|---|---|---|
| `nkrane-gemma-twi-en` | ~1B bf16 | ~4 GB, plus KV cache |

A single A10G or T4 is plenty. Scale horizontally behind a load balancer for
throughput; the service is stateless between requests apart from the loaded binder.

## Tuning knobs

| Setting | Default | Notes |
|---|---|---|
| `max_model_len` | 1024 | Raise only if your inputs are longer; KV cache grows linearly |
| `gpu_memory_utilization` | 0.85 | Fraction of VRAM vLLM may use |
| `enforce_eager` | `False` | Set `True` if you hit CUDA graph capture issues |
| batching | automatic | vLLM batches concurrent requests itself; no batching code needed |

## Verified configuration

`vllm_translator.py` was tested against `ghanaopenai/nkrane-gemma-twi-en` on an
H200 (driver 12080 / CUDA 12.8) and produces **identical bracketing** to the HF
backend on all 5 test sentences, including `<Beekeeping>`, `bee colonies` and
`<new credit facility>`.

Working pins:

```
vllm==0.11.0
torch==2.8.0
transformers==4.57.1
```

### Why these exact pins

The obvious installs fail, each for a different reason:

| Attempt | Failure |
|---|---|
| latest vLLM (0.31) | requires `torch==2.13` / CUDA 13, which the 12.8 driver cannot run |
| vLLM 0.11 + transformers 5.x | `GemmaTokenizer has no attribute all_special_tokens_extended` |
| no `hf_overrides` | `rope_scaling should have a 'rope_type' key` |

### The rope override

This checkpoint ships `rope_theta` absent and `rope_scaling: null`, which vLLM's
`ModelConfig` validation rejects. `vllm_translator.py` injects
`HF_OVERRIDES = {"rope_theta": 1000000, "rope_scaling": None}` — restoring the
base model's `rope_theta` is enough for `Gemma3ForCausalLM` to load.

### Memory

Both backends in one process: load the HF model first, then pass
`gpu_memory_utilization=0.45` to `VllmTranslator`. In production with a
dedicated GPU the default `0.85` is correct.

## Known limitation: partial-span bracketing

The marker sometimes tags a sub-span of the phrase you would want. Observed:

```
The World Bank approved a new credit facility for the national budget.

marker   -> World Bank            (in training list, so translated normally)
protect  -> new credit            (2-word entry in the protect list)
```

The protect list also contains `credit facility`, but matching is
greedy left-to-right: `new credit` matches first and occupies those tokens, so
`credit facility` is never tried. The ideal bracket is `<new credit facility>`.

The spaCy detector found the full three-word span here, so this is a genuine
trade-off: the marker is faster and purpose-trained but weaker on longer
multi-word compounds. Fixing it needs either longest-total-match selection in
`ProtectListMarker` or an NP detector that emits full spans.
