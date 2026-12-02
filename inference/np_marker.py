"""Noun-phrase detection using the nkrane-mt marker model.

Replaces the spaCy noun-chunk heuristic. The marker
(`ghanaopenai/nkrane-mt-marker-en`, DistilBERT token classifier, F1 0.81,
<5 ms) tags concrete noun phrases and named entities as B-PRESERVE / I-PRESERVE,
which lets us bracket exactly the spans that matter instead of whatever an
English parser happens to call a noun chunk.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

DEFAULT_MARKER = "ghanaopenai/nkrane-mt-marker-en"


class NounPhraseMarker:
    """Wraps the marker model and turns its spans into angle brackets."""

    def __init__(self, model_repo: str = DEFAULT_MARKER, device: str = "cuda:0",
                 max_length: int = 512):
        self.model_repo = model_repo
        self.device = device
        self.max_length = max_length
        self._tok = None
        self._model = None

    def load(self):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_repo)
        self._model = AutoModelForTokenClassification.from_pretrained(self.model_repo)
        self._model.to(self.device)
        self._model.eval()
        self._preserve_id = self._model.config.label2id.get("B-PRESERVE", 1)
        self._inside_id = self._model.config.label2id.get("I-PRESERVE", 2)
        self._torch = torch
        return self

    def spans(self, text: str) -> List[Tuple[int, int]]:
        """Char spans the marker flagged as PRESERVE."""
        if self._model is None:
            raise RuntimeError("call .load() first")
        enc = self._tok(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_length,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        with self._torch.no_grad():
            logits = self._model(**{k: v.to(self.device) for k, v in enc.items()}).logits
        ids = logits.argmax(-1)[0].tolist()

        spans, start, end = [], None, None
        for (s, e), lab in zip(offsets, ids):
            if s == e:                     # special tokens
                continue
            if lab == self._preserve_id:
                if start is not None:
                    spans.append((start, end))
                start, end = s, e
            elif lab == self._inside_id and start is not None:
                end = e
            else:
                if start is not None:
                    spans.append((start, end))
                    start, end = None, None
        if start is not None:
            spans.append((start, end))
        return [(s, e) for s, e in spans if e > s]

    def mark(self, text: str) -> Tuple[str, List[str]]:
        """Insert <...> around every span the marker flagged.

        Returns the bracketed text and the phrases found.
        """
        found = self.spans(text)
        if not found:
            return text, []
        # merge overlaps / duplicates before editing
        found.sort()
        merged = []
        for s, e in found:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        out, prev, phrases = [], 0, []
        for s, e in merged:
            phrase = text[s:e].strip(" \t\n.,;:!?")     # trim edge punctuation
            if not phrase:
                continue
            adj_s = s + (len(text[s:e]) - len(text[s:e].lstrip(" \t\n")))
            out.append(text[prev:adj_s])
            out.append(f"<{phrase}>")
            prev = adj_s + len(phrase)
            phrases.append(phrase)
        out.append(text[prev:])
        return "".join(out), phrases


def load_default_marker(device: Optional[str] = "cuda:0") -> NounPhraseMarker:
    return NounPhraseMarker(device=device or "cuda:0").load()