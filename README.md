# nkrane-gemma

Training, data-preparation and inference code for Ghana NLP Gemma MT models (`nkrane-gemma-*`).

One repo, one set of tooling, many language pairs. The first released model is
`ghanaopenai/nkrane-gemma-twi-en` (Twi ↔ English).

## Layout

```
training/     train loop, checkpoint/resume, dual chrF+val-loss early stopping
data_prep/    bracketing, chunk grouping, coverage-based tiny subset selection
inference/    translator library with auto-bracketing + bracket output policy
nouns/        noun-phrase vocabulary extracted from the training data
models/       per-model metadata (prompt format, vocab files, notes)
docs/         methodology notes
```

## Quick start — inference

```python
from inference.nkrane_gemma import NkraneTranslator

tr = NkraneTranslator(
    model_repo="ghanaopenai/nkrane-gemma-twi-en",
    noun_vocab_paths={
        "en": "nouns/nouns_en.txt",
        "tw": "nouns/nouns_tw.txt",
    },
    drop_tags=True,      # default: <brackets> are removed from the output
).load()

# In-domain text: translated normally.
tr.translate("God so loved the world that he gave his only Son.", direction="en2tw")

# Domain-specific text: unseen terms are auto-bracketed first, so the model
# copies them through instead of mistranslating them.
info = tr.translate(
    "The <World Bank> approved a new <statutory declaration> on <inflation> targets.",
    direction="en2tw",
    return_info=True,
)
print(info["auto_bracketed"])   # terms that were bracketed automatically
print(info["translation"])      # brackets dropped -> natural code-switching
```

### Bracket output policy

| `drop_tags` | Result |
|---|---|
| `True` (default) | Brackets removed from the output. Unknown terms surface as **natural code-switched English** inside the Twi sentence. |
| `False` | Brackets kept, so you can substitute each span from your own dictionary. |

```python
# keep brackets for dictionary substitution
out = tr.translate(text, direction="en2tw", drop_tags=False,
                   glossary={"World Bank": "...", "inflation": "..."})
```

### CLI

```bash
python inference/nkrane_gemma.py \
  --model ghanaopenai/nkrane-gemma-twi-en \
  --direction en2tw \
  --noun-vocab nouns/nouns_en.txt --noun-vocab-lang en \
  --text "The <World Bank> approved a new <statutory declaration>."
```

## Data provenance

The released Twi model was trained on
[`ghanaopenai/nkrane-gemma-twi-en-data`](https://huggingface.co/datasets/ghanaopenai/nkrane-gemma-twi-en-data).

**87% of that corpus is synthetic** (LLM-generated Twi↔English parallel sentences); ~13% is human-translated (JW publications, Bible). The `source_repo` column in the dataset records per-row provenance, and the noun vocabulary in `nouns/` was extracted from that same mixed corpus — treat it as a coverage guard, not as a curated Twi lexicon.

## Training

```bash
./training/run_twi_en_train.sh
```

The trainer does per-config/per-direction proportional sampling, dual-signal early
stopping (chrF **and** validation loss must both be stagnant), and saves full
optimizer/scheduler/RNG/sampler state so resumes are exact.

## License

Code: MIT. Data and model weights: CC-BY-NC-4.0, subject to upstream licences.