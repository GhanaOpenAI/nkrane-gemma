# Recipes

End-to-end jobs built on the `inference/` package.

## translate_ghana_sft.py

Translates [`ghanaopenai/ghana-sft-en`](https://huggingface.co/datasets/ghanaopenai/ghana-sft-en)
(3.83M train rows) to Twi with nkrane-gemma and pushes the result to
`ghanaopenai/ghana-sft-tw`, checkpointing every 30 minutes.

```bash
# vLLM engine (recommended; needs vllm==0.11.0 torch==2.8.0 transformers==4.57.1)
python recipes/translate_ghana_sft.py --engine vllm

# HF transformers engine fallback
python recipes/translate_ghana_sft.py --engine hf
```

Key properties:

- **Train rows only** — `train-*.parquet` shards; `test-*` is never touched.
- **Structure preservation** — tool-call blocks, fenced code, JSON, LaTeX,
  inline code, URLs, known HTML tags, markdown tables and `{placeholders}` are
  never sent to the model; markdown list/heading markers are detached and
  everything is reassembled byte-exactly.
- **Entity + terminology protection** — uses the repo's `auto_bracket`
  (1.39M-term protect list, marker model, spaCy NER) so named entities and
  unseen terms are copied through, with `repair_tags` forcing every bracketed
  span byte-exact.
- **Dedup cache** — repeated segments (e.g. identical system prompts) are
  translated once; greedy decoding makes this safe.
- **Only `messages` is translated** — `conversations` is derived from the
  translated messages (verified 1:1), all other columns are copied verbatim.
- **Checkpoints** — 2,000-row part files under `out/`, uploaded every 30 min to
  `_parts/` in the target repo (outside the `data/` config glob); finished
  shards are consolidated to `data/<subset>/<file>` so the dataset loads
  progressively. Resumable via `progress.json`.

See `python recipes/translate_ghana_sft.py --help` for the full flag list
(`--engine`, `--work`, `--limit-shards`, `--limit-rows`, `--only`,
`--checkpoint-rows`, `--checkpoint-secs`, `--no-upload`).
