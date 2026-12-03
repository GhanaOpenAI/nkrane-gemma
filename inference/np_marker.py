"""Noun-phrase detection using the nkrane-mt marker model.

`ghanaopenai/nkrane-mt-marker-en` is a DistilBERT token classifier with
labels O / B-PRESERVE / I-PRESERVE, trained to tag exactly the concrete noun
phrases and named entities worth preserving for MT. This replaces the spaCy
noun-chunk heuristic as the *detector*.

Note: the marker only tells us *what* to protect. Deciding *whether* to protect
it (is it in the training vocabulary?) and whether a protect-list term appears
in a noun position still uses a dependency parse, so spaCy remains a dependency
for that part only.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

DEFAULT_MARKER = "ghanaopenai/nkrane-mt-marker-en"
TAG_RE = re.compile(r"<([^<>]+)>")

# em/en dashes and NBSP break the marker's tokenisation; normalise first
DASHES = re.compile(r"[\u2014\u2015\u2013\u2212\u00a0\u2011]")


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

    @staticmethod
    def _tidy(text: str) -> str:
        return re.sub(r"[ \t]+", " ", DASHES.sub(" ", text))

    _WORD_JOIN = "-"

    @classmethod
    def _snap_to_words(cls, text: str, spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Expand subword spans to full word boundaries.

        The token classifier can flag only part of a word (e.g. ``Bee`` in
        ``Beekeeping``), which would otherwise emit ``<Bee>keeping`` and hide
        the term from the protect list.
        """
        out = []
        for s, e in spans:
            while s > 0 and (text[s - 1].isalnum() or text[s - 1] in cls._WORD_JOIN):
                s -= 1
            while e < len(text) and (text[e].isalnum() or text[e] in cls._WORD_JOIN):
                e += 1
            out.append((s, e))
        return out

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
        # BertTokenizer emits token_type_ids, but DistilBertForTokenClassification
        # does not accept them; drop them before the forward pass.
        enc.pop("token_type_ids", None)
        with self._torch.no_grad():
            logits = self._model(**{k: v.to(self.device) for k, v in enc.items()}).logits
        ids = logits.argmax(-1)[0].tolist()

        spans, start, end = [], None, None
        for (s, e), lab in zip(offsets, ids):
            if s == e:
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

        The marker works on dash-normalised text; brackets are applied to the
        tidied string so char offsets line up.
        """
        tidy = self._tidy(text)
        found = self._snap_to_words(tidy, self.spans(tidy))
        if not found:
            return tidy, []
        found.sort()
        merged = []
        for s, e in found:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        out, prev, phrases = [], 0, []
        for s, e in merged:
            raw = tidy[s:e]
            phrase = raw.strip(" \t\n.,;:!?\"'()")
            if not phrase:
                continue
            adj_s = s + (len(raw) - len(raw.lstrip(" \t\n")))
            if adj_s < prev:
                continue
            out.append(tidy[prev:adj_s])
            out.append(f"<{phrase}>")
            prev = adj_s + len(phrase)
            phrases.append(phrase)
        out.append(tidy[prev:])
        return "".join(out), phrases