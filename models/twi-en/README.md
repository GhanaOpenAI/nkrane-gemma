# nkrane-gemma-twi-en

| | |
|---|---|
| HF model | [`ghanaopenai/nkrane-gemma-twi-en`](https://huggingface.co/ghanaopenai/nkrane-gemma-twi-en) |
| HF data | [`ghanaopenai/nkrane-gemma-twi-en-data`](https://huggingface.co/datasets/ghanaopenai/nkrane-gemma-twi-en-data) |
| Base | `AfriSpeech/gemma-3-1b-translate-sft-best` (Gemma-3-1B) |
| Directions | `en2tw`, `tw2en` |
| Train rows | 615,094 |
| Noun vocab | `nouns/nouns_en.txt` (en source), `nouns/nouns_tw.txt` (tw source) |
| Provenance | 87.1% synthetic (Gemini), 6.5% JW, 6.4% Bible |

## Prompt format

```
<bos><start_of_turn>user\nTranslate the text to Twi: <TEXT><end_of_turn>\n<start_of_turn>model\n
```

Stop on `<end_of_turn>`. Greedy decoding.

## Chinese

Some training rows carry Chinese as a third language. It is **not** a supported
direction of this model — it was included as training signal so the model saw
multiple renderings of the same English content, which sharpens the en↔tw mapping.
