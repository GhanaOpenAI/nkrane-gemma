# Recipes

End-to-end jobs built on the `inference/` package.

## translate_ghana_sft.py

Translates [`ghanaopenai/ghana-sft-en`](https://huggingface.co/datasets/ghanaopenai/ghana-sft-en)
to Twi with nkrane-gemma and pushes the result to
`ghanaopenai/ghana-sft-tw`, checkpointing every 30 minutes.

```bash
# vLLM engine (recommended; needs vllm==0.11.0 torch==2.8.0 transformers==4.57.1)
python recipes/translate_ghana_sft.py --engine vllm

# HF transformers engine fallback
python recipes/translate_ghana_sft.py --engine hf
```

Key properties:

- **Train rows only** — `train-*.parquet` shards; `test-*` is never touched.
- **Sampling (`--rest-frac`)** — with `--rest-frac 1.0` (balanced 50/50), all
  `ghana_chat` rows are translated plus a deterministic stride sample of the
  other subsets totalling the same row count; per-shard targets are stored
  in `progress.json` so the sample is reproducible.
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
- **ghana_chat tool context stays English** — retrieved search reports
  (`tool` turns) are context, not model speech, and are never translated.
- **One canonical format** — OpenAI-style `messages`
  (`role`/`content`, `reasoning_content` preserved) carries system prompts,
  tool calls and tool turns; `messages_en` is the English source. ShareGPT
  `conversations` duplicates are dropped.
- **Assistant turns only** — user/system/tool inputs and reasoning stay
  English; only assistant content is translated.
- **Unified schema** — every output file shares one schema (the union of the
  source subsets' columns plus `messages_en`; fields a subset lacks stay
  null) so the HF viewer loads all subsets as one split.
- **Dual columns** — only `messages` is translated; the output keeps the
  source as `messages_en` / `conversations_en` alongside the translated
  `messages` / `conversations` (derived 1:1); all other columns verbatim.
- **Checkpoints** — 2,000-row part files under `out/`, uploaded every 30 min to
  `_parts/` in the target repo (outside the `data/` config glob); finished
  shards are consolidated to `data/<subset>/<file>` so the dataset loads
  progressively. Resumable via `progress.json`.

See `python recipes/translate_ghana_sft.py --help` for the full flag list
(`--engine`, `--work`, `--limit-shards`, `--limit-rows`, `--only`,
`--checkpoint-rows`, `--checkpoint-secs`, `--no-upload`).
