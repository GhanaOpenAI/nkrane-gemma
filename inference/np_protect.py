"""Bracket terms from the protect list only when they are used as nouns.

A word on the protect list ("beekeeping") can be a noun ("Beekeeping is a
practice") or a verb ("They are beekeeping"). POS alone is not enough — spaCy
tags the gerund subject "Beekeeping" as VERB. The rule below uses the
dependency relation to decide whether the token is functioning as a noun.

Lookup is position-driven: for each token position we probe at most
`max_words` n-grams against a set, so cost is O(sentence_length * max_words)
set lookups rather than a scan over the whole term list.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# dependencies meaning "this token is a noun/term in a noun phrase"
NOUN_DEPS = {
    "nsubj", "nsubjpass", "obj", "dobj", "iobj", "pobj", "attr", "nmod",
    "appos", "compound", "npmod", "conj", "flat", "fixed", "nummod", "obl", "expl",
}
# the subset that unambiguously marks a gerund/participle as noun-like; "conj" is
# excluded because it is ambiguous between noun and verb coordination
GERUND_ARG_DEPS = {
    "nsubj", "nsubjpass", "obj", "dobj", "iobj", "pobj", "attr", "nmod",
    "appos", "oprd", "npmod",
}
# dependencies meaning "this token IS the verb"
VERB_DEPS = {"ROOT", "aux", "auxpass", "acomp", "xcomp", "ccomp", "advcl",
             "csubj", "parataxis", "cop"}

_NOUN_POS = {"NOUN", "PROPN"}
_NON_NOUN_POS = {"PRON", "DET", "AUX", "ADP", "CCONJ", "SCONJ", "PART"}


def is_noun_position(tok) -> bool:
    """True when `tok` is functioning as a noun (or noun-like argument)."""
    if tok.pos_ in _NOUN_POS:
        return True
    if tok.pos_ in _NON_NOUN_POS:
        return False
    if tok.dep_ in VERB_DEPS:
        return False
    # A gerund/participle counts as a noun only in an unambiguous argument slot.
    # "conj" is deliberately excluded: it can conjoin nouns or verbs, and
    # "caring for and managing bee colonies" must not bracket "managing".
    if tok.dep_ in GERUND_ARG_DEPS and tok.pos_ in ("VERB", "ADJ", "X", "NUM"):
        return True
    return False


def span_is_nounish(tokens) -> bool:
    """A matched span is a term only if its head is a noun and no token in it
    is functioning as a finite verb."""
    if not tokens:
        return False
    head = tokens[-1]
    if not is_noun_position(head):
        return False
    for t in tokens[:-1]:
        if t.dep_ in VERB_DEPS or t.pos_ == "AUX":
            return False
    return True


_PUNCT = ".,;:!?\"'()[]{}<>"


def _norm(tok_text: str) -> str:
    return tok_text.lower().strip(_PUNCT)


def _bracketed_token_indices(doc) -> set:
    """Token indices that sit inside an existing <...> span."""
    inside = set()
    depth = 0
    for i, t in enumerate(doc):
        if depth > 0:
            inside.add(i)
        tx = t.text
        if tx.startswith("<"):
            depth += 1
        if tx.endswith(">"):
            depth = max(0, depth - 1)
    return inside


class ProtectListMarker:
    """Brackets protect-list terms found in noun positions in the text."""

    def __init__(self, protect_path: str, max_words: int = 4):
        self.max_words = max_words
        self.terms: set = set()
        self.counts: Dict[str, int] = {}
        self._load(protect_path)

    def _load(self, path: str):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    t = parts[0].strip().lower()
                    if not t or not (1 <= len(t.split()) <= self.max_words):
                        continue
                    self.terms.add(t)
                    if len(parts) > 1 and parts[1].strip().isdigit():
                        self.counts[t] = int(parts[1])
        except FileNotFoundError:
            return

    def load(self):
        return self

    def __len__(self):
        return len(self.terms)

    # ---------- fast matching ----------
    def _ngrams(self, norm: List[str], i: int, n: int):
        """Yield candidate strings for the span starting at i, longest first."""
        max_len = min(self.max_words, n - i)
        for length in range(max_len, 0, -1):
            parts = [x for x in norm[i:i + length] if x not in ("-", "–", "—")]
            if not parts:
                continue
            yield " ".join(parts)                    # "new credit facility"
            if len(parts) > 1:
                yield "-".join(parts)                # "human-made"

    def find_in_doc(self, doc) -> List[Tuple[int, int, str]]:
        toks = list(doc)
        n = len(toks)
        if n == 0 or not self.terms:
            return []
        norm = [_norm(t.text) for t in toks]
        terms = self.terms
        hits = []
        used = set()
        # never bracket inside an existing <...> span: that would nest brackets
        already = _bracketed_token_indices(doc)
        for i in range(n):
            if i in used or i in already or not norm[i]:
                continue
            for cand in self._ngrams(norm, i, n):
                if cand not in terms:
                    continue
                length = len(cand.replace("-", " ").split())
                # map candidate back to a token span
                span_toks, j = [], i
                while j < n and len(span_toks) < max(1, len(cand.split())):
                    span_toks.append(toks[j])
                    j += 1
                if not span_is_nounish(span_toks):
                    continue
                text = " ".join(t.text for t in span_toks)
                if any(k in used for k in range(i, j)):
                    continue
                hits.append((i, j, text))
                for k in range(i, j):
                    used.add(k)
                break
        return hits

    def mark(self, text: str, doc) -> Tuple[str, List[str]]:
        """Insert brackets around protect-list terms used as nouns."""
        if not self.terms:
            return text, []
        hits = self.find_in_doc(doc)
        if not hits:
            return text, []
        out, prev, applied = [], 0, []
        for start, end, phrase in sorted(hits):
            cs = doc[start].idx
            ce = doc[end - 1].idx + len(doc[end - 1].text)
            if cs < prev:
                continue
            out.append(text[prev:cs])
            out.append("<%s>" % phrase)
            prev = ce
            applied.append(phrase)
        out.append(text[prev:])
        return "".join(out), applied


TIDY = re.compile(r"\s*-\s*")


def tidy(text: str) -> str:
    return re.sub(r"[ \t]+", " ", TIDY.sub("-", text))