# nkrane-gemma

Ghana NLP Gemma translation models — code, noun vocabulary, and inference utilities.

- Model: [`ghanaopenai/nkrane-gemma-twi-en`](https://huggingface.co/ghanaopenai/nkrane-gemma-twi-en)
- Data: [`ghanaopenai/nkrane-gemma-twi-en-data`](https://huggingface.co/datasets/ghanaopenai/nkrane-gemma-twi-en-data)
- Live demo: [`ghanaopenai/gemma-twi-demo`](https://huggingface.co/spaces/ghanaopenai/gemma-twi-demo)

---

## Quickstart

```bash
pip install -r requirements.txt
```

```python
from inference.nkrane_gemma import NkraneTranslator

tr = NkraneTranslator(model_repo="ghanaopenai/nkrane-gemma-twi-en").load()

# English -> Twi
tr.translate("God so loved the world that he gave his only Son.", direction="en2tw")
# -> Onyankopɔn dɔ wiase araa ma ɔde ne ba koro no mae.

# Twi -> English
tr.translate("Onyankopɔn dɔ wiase arama ma ɔmaa ne Ba.", direction="tw2en")
```

That's all — the task prefix and the noun vocabulary are handled for you.

This is the same code that powers the live demo at
[`ghanaopenai/gemma-twi-demo`](https://huggingface.co/spaces/ghanaopenai/gemma-twi-demo) —
same model, same bundled vocabulary files, same noun-position rule, greedy
decoding, and the same `192` token cap. Output matches the demo for the same
input.

Two things to match exactly if you are comparing against the demo:
- `drop_tags=True` (the demo drops brackets by default)
- `max_new_tokens=192` (the demo's default)


Command line:

```bash
python inference/nkrane_gemma.py \
  --model ghanaopenai/nkrane-gemma-twi-en \
  --direction en2tw \
  --text "God so loved the world that he gave his only Son."
```

---

## Bracket output

Bracket behaviour is the one thing worth knowing about.

| Setting | Result |
|---|---|
| `drop_tags=True` **(default)** | Brackets removed from the output. Unseen terms surface as **natural code-switched English** inside the Twi sentence. |
| `drop_tags=False` | Brackets kept, so you can substitute each span from your own dictionary. |

```python
# keep brackets, then substitute from your glossary
out = tr.translate(
    "The World Bank approved a new statutory declaration on inflation targets.",
    direction="en2tw",
    drop_tags=False,
    glossary={"statutory declaration": "<correct Twi term>"},
)
```

---

## Automatic bracketing

For **English → Twi**, any English noun phrase in your input that is **not** in the 423,926-phrase vocabulary extracted from this model's training data gets wrapped in angle brackets before translation. The model then copies that span through instead of mistranslating it.

Phrases that *are* in the vocabulary are left alone and translated normally — known words are never bracketed.

```python
info = tr.translate(
    "The statutory instrument was gazetted after the court issued an interlocutory injunction.",
    direction="en2tw",
    return_info=True,
)

info["auto_bracketed"]       # ['statutory instrument', 'interlocutory injunction']
info["translation"]          # brackets dropped by default
info["raw"]                  # generation before bracket policy is applied
```

Auto-bracketing runs on `en2tw` only — the noun-phrase detector is English-specific. For `tw2en` supply an equivalent Twi detector and extend `auto_bracket_directions`.

Detection is the marker model, which tags exactly the concrete phrases worth
preserving; the trade-off with any detector is recall.

**Why this exists:** this model is much stronger on general prose than on specialised terminology (finance, legal, medical, technical). Bracketing is the recommended pattern for domain-specific text.

---

## Installation

```bash
pip install -r requirements.txt
```

Needs Python 3.10+, `torch` and `transformers`. Noun-phrase detection uses
[`ghanaopenai/nkrane-mt-marker-en`](https://huggingface.co/ghanaopenai/nkrane-mt-marker-en),
downloads on first use, and takes under 10 ms per sentence.

`spacy` is needed only for the dependency parse behind the protect-list
noun-position rule:

```bash
python -m spacy download en_core_web_sm
```

---

## Supported models

| Model | Directions |
|---|---|
| `ghanaopenai/nkrane-gemma-twi-en` | `en2tw`, `tw2en` |

Chinese is not an exposed direction. It appears in the training data only, as extra signal for the English↔Twi mapping.

---

## Production deployment (vLLM)

For high-throughput serving, run the same models through vLLM's engine
(paged attention + continuous batching) instead of the default HF backend.
The endpoints, auto-bracketing and bracket policy are identical.

```bash
pip install -r requirements-vllm.txt

python deploy/vllm_server.py --model ghanaopenai/nkrane-gemma-twi-en --port 8000
```

```bash
curl localhost:8000/translate -H 'Content-Type: application/json' -d '{
  "text": "The statutory instrument was gazetted yesterday.",
  "direction": "en2tw",
  "keep_brackets": false
}'
```

In Python, `VllmTranslator` is a drop-in for `NkraneTranslator`:

```python
from inference.vllm_translator import VllmTranslator as NkraneTranslator

tr = NkraneTranslator(model_repo="ghanaopenai/nkrane-gemma-twi-en").load()
tr.translate("God so loved the world.", direction="en2tw")

# batch many sentences in one engine call
tr.translate_many(["text one.", "text two."], direction="en2tw")
```

It also exposes an OpenAI-compatible `/v1/chat/completions` endpoint, and there
is a serverless Modal variant in `deploy/modal_vllm.py`.

Full details — GPU sizing, tuning, the expanded-vocab caveat — in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

---

## License

Code: MIT. Model weights and data: CC-BY-NC-4.0, subject to upstream licences.