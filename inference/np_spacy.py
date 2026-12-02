"""spaCy noun-phrase detection with strict quality filters.

Plain `doc.noun_chunks` is noisy: it emits bare common nouns ("practice"),
spans that swallow adverbials ("most commonly honey bees"), chunks led by
gerunds ("managing bee colonies"), and it splits hyphenated compounds
("human - made hives"). Bracketting the wrong spans harms translation, so this
detector keeps only phrases that look like genuine preservable terms.

Filters:
  - drop leading determiners, adverbials, gerunds/verbs, conjunctions,
    prepositions and function words from the front of the chunk
  - the remaining head must be a NOUN or PROPN
  - no adverbial / finite-verb / auxiliary / punctuation token may remain
    inside the span
  - a preposition is only tolerated as "of" inside a compound
  - hyphenated compounds are normalised first so spaCy does not split them
  - bare single common nouns are rejected (only proper nouns are)
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

LEADING_STRIP = {"of", "the", "a", "an", "and", "or", "for", "to", "in", "on",
                 "with", "his", "her", "their", "its", "our", "your", "my"}
BAD_INNER = {"ADV", "AUX", "SCONJ", "CCONJ", "INTJ", "PART", "SYM", "X", "PUNCT"}
HEAD_OK = {"NOUN", "PROPN"}
MIN_CHARS = 3


class SpacyNounPhraseDetector:
    def __init__(self, model: str = "en_core_web_sm", max_words: int = 6,
                 allow_single_common_nouns: bool = False):
        self.model_name = model
        self.max_words = max_words
        self.allow_single_common_nouns = allow_single_common_nouns
        self._nlp = None

    def load(self):
        import spacy
        self._nlp = spacy.load(self.model_name, disable=["ner", "lemmatizer"])
        # one throwaway parse: spaCy's first nlp() call is ~1s of lazy
        # initialisation, which we pay here instead of on the first request
        try:
            self._nlp("Warming up the noun phrase detector.")
        except Exception:
            pass
        return self

    # ---------- helpers ----------
    @staticmethod
    def _tidy(text: str) -> str:
        # "human - made" / "human -made" -> "human-made" so spaCy keeps it whole
        text = re.sub(r"\s*-\s*", "-", text)
        return re.sub(r"[ \t]+", " ", text)

    def _clean_span(self, chunk) -> Optional[str]:
        toks = list(chunk)

        # strip everything from the front that is not part of the term itself
        i = 0
        while i < len(toks) and (
            toks[i].pos_ in {"DET", "ADV", "VERB", "AUX", "CCONJ", "SCONJ", "ADP", "PART"}
            or toks[i].text.lower() in LEADING_STRIP
            or toks[i].is_punct
        ):
            i += 1
        toks = toks[i:]
        if not toks:
            return None

        head = toks[-1]
        if head.pos_ not in HEAD_OK:
            return None
        # tokens that are part of a hyphen-joined compound are exempt from the
        # inner-part-of-speech ban: "human-made", "state-owned", "community-based"
        hyphen_join = {i for i, t in enumerate(toks) if t.text == "-"}
        protected = set()
        for i in hyphen_join:
            protected.update({i - 1, i + 1})
        if any(t.pos_ in BAD_INNER for j, t in enumerate(toks[:-1])
               if j not in protected):
            return None
        for t in toks:
            if t.pos_ == "ADP" and t.text.lower() != "of":
                return None

        # slice the original text so hyphenated compounds keep their exact form
        src = toks[0].doc.text
        phrase = src[toks[0].idx: toks[-1].idx + len(toks[-1].text)].strip()
        if len(phrase) < MIN_CHARS:
            return None
        if len(toks) > self.max_words:
            return None
        if all(t.is_stop or t.pos_ in {"DET", "ADP", "PRON"} for t in toks):
            return None
        if len(toks) == 1 and head.pos_ == "NOUN" and not self.allow_single_common_nouns:
            return None
        return phrase

    # ---------- public ----------
    def phrases(self, text: str) -> List[str]:
        doc = self._nlp(self._tidy(text))
        out, seen = [], set()
        for chunk in doc.noun_chunks:
            p = self._clean_span(chunk)
            if not p:
                continue
            k = p.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(p)
        return out

    def parse(self, text: str):
        """Return (tidied_text, spacy doc) so other detectors can reuse the parse."""
        tidy = self._tidy(text)
        return tidy, self._nlp(tidy)

    def mark(self, text: str) -> Tuple[str, List[str]]:
        tidy = self._tidy(text)
        doc = self._nlp(tidy)
        return self.mark_doc(tidy, doc)

    def mark_doc(self, tidy: str, doc) -> Tuple[str, List[str]]:
        """Bracket accepted phrases, matching against the tidied text."""
        found = self.phrases(tidy)
        if not found:
            return tidy, []
        result, applied = tidy, []
        for p in found:
            if f"<{p}>" in result:
                continue
            pat = re.compile(r"(?<![\w<>])" + re.escape(p) + r"(?![\w<>])")
            if pat.search(result):
                result = pat.sub(f"<{p}>", result, count=1)
                applied.append(p)
        return result, applied


def load_default() -> SpacyNounPhraseDetector:
    return SpacyNounPhraseDetector().load()