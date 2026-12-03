"""Bracket terms from the protect list only when they are used as nouns.

A word on the protect list ("beekeeping") can be a noun ("Beekeeping is a
practice") or a verb ("They are beekeeping"). POS alone is not enough — spaCy
tags the gerund subject "Beekeeping" as VERB. The rule below uses the
dependency relation to decide whether the token is functioning as a noun.

Lookup is position-driven: for each token position we probe at most
`max_words` n-grams against a set, so cost is O(sentence_length * max_words)
set lookups rather than a scan over the whole term list.

Span selection is longest-total-match, and each match is widened to the
enclosing spaCy noun phrase. Without the widening a partial entry like
"new credit" wins over the longer "credit facility" that starts later, and
neither spans the full "new credit facility".
"""
from __future__ import annotations

import re
from typing import List, Tuple

# dependencies meaning "this token is a noun/term in a noun phrase"
NOUN_DEPS = {
    "nsubj", "nsubjpass", "obj", "dobj", "iobj", "pobj", "attr", "nmod",
    "appos", "compound", "npmod", "conj", "flat", "fixed", "nummod", "obl", "expl",
}
# dependencies meaning "this token IS the verb"
VERB_DEPS = {"ROOT", "aux", "auxpass", "acomp", "xcomp", "ccomp", "advcl",
             "csubj", "parataxis", "cop"}
# the subset that unambiguously marks a gerund as noun-like; "conj" is excluded
# because it is ambiguous between noun and verb coordination
GERUND_ARG_DEPS = {
    "nsubj", "nsubjpass", "obj", "dobj", "iobj", "pobj", "attr", "nmod",
    "appos", "oprd", "npmod",
}

_NOUN_POS = {"NOUN", "PROPN"}
_NON_NOUN_POS = {"PRON", "DET", "AUX", "ADP", "CCONJ", "SCONJ", "PART"}


def is_noun_position(tok) -> bool:
    """True when `tok` is functioning as a noun (or noun-like argument)."""
    if tok.pos_ in _NOUN_POS:
        return True
    if tok.pos_ in _NON_NOUN_POS:
        return False
    # Attributive gerunds ("Beekeeping [and bee colonies]") are nouns, even
    # though the tagger calls them VERB/VBG/amod. Past participles ("loved",
    # "elected") are deliberately excluded.
    if tok.pos_ == "VERB" and tok.tag_ == "VBG" and tok.dep_ == "amod":
        return True
    if tok.dep_ in VERB_DEPS:
        return False
    if tok.dep_ in GERUND_ARG_DEPS and tok.pos_ in ("VERB", "ADJ", "X", "NUM"):
        return True
    return False


def span_is_nounish(tokens) -> bool:
    """A span is a term only if its head is a noun and no token in it is
    functioning as a finite verb."""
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


def _bracket_char_intervals(text: str) -> List[Tuple[int, int]]:
    """Character ranges of existing ``<...>`` spans in `text`."""
    out: List[Tuple[int, int]] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch == "<":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
            if depth == 0:
                out.append((start, i + 1))
    return out


class ProtectListMarker:
    """Brackets protect-list terms found in noun positions in the text."""

    def __init__(self, protect_path: str, max_words: int = 4):
        self.max_words = max_words
        self.terms: set = set()
        self._load(protect_path)

    def _load(self, path: str):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    t = line.split("\t", 1)[0].strip().lower()
                    if not t or not (1 <= len(t.split()) <= self.max_words):
                        continue
                    self.terms.add(t)
        except FileNotFoundError:
            return

    def load(self):
        return self

    def __len__(self):
        return len(self.terms)

    # ---------- candidates ----------
    def _ngrams(self, norm: List[str], i: int, n: int):
        """Candidate strings for the span starting at i, longest first."""
        max_len = min(self.max_words, n - i)
        for length in range(max_len, 0, -1):
            parts = [x for x in norm[i:i + length]
                     if x and x not in ("-", "–", "—")]
            if not parts:
                continue
            yield " ".join(parts)
            if len(parts) > 1:
                yield "-".join(parts)

    def _token_span_for(self, toks, cand: str, i: int):
        """Map a candidate string back to a token span starting at i."""
        # A single text token can itself contain a hyphen ("co-founder").
        if _norm(toks[i].text) == cand:
            return i, i + 1
        # Otherwise count the word parts, treating space and hyphen as
        # separators, and consume that many non-punctuation tokens.
        target = len([p for p in re.split(r"[\s\-–—]+", cand) if p])
        span, j = 0, i
        while j < len(toks) and span < target:
            if _norm(toks[j].text) not in ("", "-", "–", "—"):
                span += 1
            j += 1
        if span != target:
            return None
        return i, j

    def _widen_to_noun_phrase(self, doc, i: int, j: int,
                              chunks) -> Tuple[int, int]:
        """Widen a token span to the enclosing spaCy noun phrase if there is
        one. This is what turns a partial ``new credit`` match into the full
        ``new credit facility`` when the list holds both ``new credit`` and
        ``credit facility`` but not the three-word form."""
        best_i, best_j = i, j
        best_len = j - i
        for a, b in chunks:
            if a <= i and j <= b and (b - a) > best_len:
                best_i, best_j, best_len = a, b, b - a

        # Keep the widened span inside the conjunct that contains the match.
        # spaCy noun chunks span coordination ("credit facility and credit
        # facility"); widening across it would bracket the whole phrase.
        coord = ("CCONJ", "SCONJ")
        conj_words = {"and", "or", "but", "nor", "yet", "so"}
        stop_punct = {",", ";", ":"}
        left = best_i
        for k in range(i - 1, best_i - 1, -1):
            t = doc[k]
            if t.pos_ in coord or t.lower_ in conj_words or t.text in stop_punct:
                left = k + 1
                break
        right = best_j
        for k in range(j, best_j):
            t = doc[k]
            if t.pos_ in coord or t.lower_ in conj_words or t.text in stop_punct:
                right = k
                break
        best_i, best_j = left, right

        # strip a leading determiner or possessive the widened span now includes
        while best_i < best_j and (
            doc[best_i].pos_ == "DET" or doc[best_i].dep_ in ("poss", "det")
        ):
            best_i += 1
        # and a trailing preposition
        while best_j > best_i and doc[best_j - 1].pos_ in ("ADP", "PUNCT"):
            best_j -= 1
        if best_j <= best_i:
            return i, j
        return best_i, best_j

    def _candidates(self, doc, skip_intervals=()):
        toks = list(doc)
        n = len(toks)
        if n == 0 or not self.terms:
            return []
        norm = [_norm(t.text) for t in toks]
        terms = self.terms
        already = _bracketed_token_indices(doc)
        chunks = [(nc.start, nc.end) for nc in doc.noun_chunks]
        cands = []
        seen_spans = set()
        for i in range(n):
            if i in already or not norm[i]:
                continue
            for cand in self._ngrams(norm, i, n):
                if cand not in terms:
                    continue
                span = self._token_span_for(toks, cand, i)
                if span is None:
                    continue
                i2, j2 = span
                i2, j2 = self._widen_to_noun_phrase(doc, i2, j2, chunks)
                # widening can grow a span into an existing <...> region; never
                # bracket across it, or the output ends up with nested brackets
                if any(k in already for k in range(i2, j2)):
                    continue
                cs = toks[i2].idx
                ce = toks[j2 - 1].idx + len(toks[j2 - 1].text)
                if any(cs < e and s < ce for s, e in skip_intervals):
                    continue
                if (i2, j2) in seen_spans:
                    continue
                if not span_is_nounish(toks[i2:j2]):
                    continue
                seen_spans.add((i2, j2))
                cands.append((i2, j2, " ".join(t.text for t in toks[i2:j2])))
        return cands

    @staticmethod
    def _longest_total(cands):
        """Weighted interval scheduling: maximum total tokens covered by
        non-overlapping spans. Ties resolve to the earlier span."""
        if not cands:
            return []
        ordered = sorted(cands, key=lambda c: (c[1], c[0]))
        n = len(ordered)
        best = [0] * (n + 1)
        choice = [None] * (n + 1)
        ends = [c[1] for c in ordered]
        starts = [c[0] for c in ordered]
        for k in range(1, n + 1):
            skip = best[k - 1]
            # last span that ends at or before this one starts
            lo, hi = 0, k - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if ends[mid] <= starts[k - 1]:
                    lo = mid + 1
                else:
                    hi = mid
            take = best[lo] + (ends[k - 1] - starts[k - 1])
            if take >= skip:
                best[k] = take
                choice[k] = lo
            else:
                best[k] = skip
        picked = []
        k = n
        while k > 0:
            if choice[k] is not None and best[k] != best[k - 1]:
                picked.append(ordered[k - 1])
                k = choice[k]
            else:
                k -= 1
        return sorted(picked)

    def find_in_doc(self, doc, skip_intervals=()) -> List[Tuple[int, int, str]]:
        return self._longest_total(self._candidates(doc, skip_intervals))

    def mark(self, text: str, doc) -> Tuple[str, List[str]]:
        """Insert brackets around protect-list terms used as nouns."""
        if not self.terms:
            return text, []
        hits = self.find_in_doc(doc, _bracket_char_intervals(text))
        if not hits:
            return text, []
        out, prev, applied = [], 0, []
        for start, end, phrase in sorted(hits):
            cs = doc[start].idx
            ce = doc[end - 1].idx + len(doc[end - 1].text)
            if cs < prev:
                continue
            span = text[cs:ce]
            out.append(text[prev:cs])
            out.append("<%s>" % span)
            prev = ce
            applied.append(span)
        out.append(text[prev:])
        return "".join(out), applied


TIDY = re.compile(r"\s*-\s*")


def tidy(text: str) -> str:
    return re.sub(r"[ \t]+", " ", TIDY.sub("-", text))