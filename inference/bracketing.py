"""Shared bracketing logic for every nkrane-gemma backend.

Both the HF (`nkrane_gemma.py`) and vLLM (`vllm_translator.py`) backends inherit
this mixin, so the noun-phrase detection, the training-data vocabulary filter and
the protect-list/noun-position rule exist in exactly one place. A change to
bracketing quality applies to both backends simultaneously.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple

BUNDLED_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "vocab", "nouns_en.txt")
BUNDLED_PROTECT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "vocab", "protect_nouns.tsv")


class BracketingMixin:
    """Mixin providing bracketing. Expects these dataclass fields:
    noun_vocab_paths, protect_vocab_path, use_protect_list,
    auto_bracket_directions, _vocab, _detector, _protect
    """

    # ---------- vocab ----------
    def _load_vocab(self, path: str, min_count: int = 1) -> Set[str]:
        """Read `phrase<TAB>count`, dropping anything seen fewer than min_count
        times in the training corpus. The bundled file is already filtered to
        count>=3, so the default is 1 (everything in it)."""
        out = set()
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                term = parts[0].strip().lower()
                if not term:
                    continue
                count = int(parts[1]) if len(parts) > 1 and parts[1].strip().isdigit() else min_count
                if count >= min_count:
                    out.add(term)
        return out

    def _load_vocab_paths(self) -> Dict[str, Set[str]]:
        paths = self.noun_vocab_paths or {"en": BUNDLED_VOCAB}
        return {lang: self._load_vocab(p) for lang, p in paths.items()}

    # ---------- lazy components ----------
    def _get_detector(self):
        if self._detector is None:
            from inference.np_spacy import SpacyNounPhraseDetector
            self._detector = SpacyNounPhraseDetector().load()
        return self._detector

    def _get_protect(self):
        if self._protect is None:
            from inference.np_protect import ProtectListMarker
            path = self.protect_vocab_path or BUNDLED_PROTECT
            self._protect = ProtectListMarker(path).load() if os.path.exists(path) else None
            if self._protect is None:
                print("[nkrane] protect list not found at %s; running without it" % path)
        return self._protect

    def prewarm(self):
        """Pay spaCy's ~1s lazy init at load time, not on the first request."""
        try:
            self._get_detector()
            if self.use_protect_list:
                self._get_protect()
        except Exception as e:
            print("[nkrane] prewarm warning: %s" % e)

    # ---------- bracketing ----------
    def detect_noun_phrases(self, text: str) -> Tuple[str, List[str]]:
        """Bracket the real noun phrases in `text` (filtered spaCy chunks)."""
        return self._get_detector().mark(text)

    def auto_bracket(self, text: str) -> Tuple[str, List[str]]:
        """Bracket terms the model has never seen as noun phrases.

        Two sources of brackets, both keyed on the training-data noun list:

          1. Noun phrases found by the detector. If a phrase IS in our list the
             model has translated it before, so brackets are removed and it is
             translated normally. If it is NOT in our list it stays bracketed
             and gets copied through.
          2. The protect list (nouns from external corpora absent from our
             list). Bracketed only when they appear in a *noun position*, so
             verbal uses are left alone.
        """
        seen = self._vocab.get("en", set())
        detector = self._get_detector()
        tidy, doc = detector.parse(text)

        result, phrases = detector.mark_doc(tidy, doc)
        bracketed: List[str] = []
        for phrase in phrases:
            if phrase.lower() not in seen:
                bracketed.append(phrase)
            else:
                result = result.replace("<%s>" % phrase, phrase)

        if self.use_protect_list:
            protect = self._get_protect()
            if protect:
                # re-parse the bracketed text: `doc` was parsed before the
                # brackets were inserted, so its token offsets do not mark the
                # existing spans and the protect matcher would nest brackets.
                doc_b = detector._nlp(result) if bracketed else doc
                result2, prot_phrases = protect.mark(result, doc_b)
                if prot_phrases:
                    result = result2
                    for ph in prot_phrases:
                        if ph.lower() not in seen:
                            bracketed.append(ph)

        return result, sorted(set(bracketed))