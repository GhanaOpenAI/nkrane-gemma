"""Bracketing with the marker model as the noun-phrase detector.

`ghanaopenai/nkrane-mt-marker-en` detects the candidate noun phrases. spaCy is
used for exactly one thing: the dependency parse behind the protect-list
noun-position rule, and it is loaded lazily only when that rule runs.
"""
from __future__ import annotations

import os
from typing import Dict, List, Set, Tuple

BUNDLED_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "vocab", "nouns_en.txt")
BUNDLED_PROTECT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "vocab", "protect_nouns.tsv")
DEFAULT_MARKER = "ghanaopenai/nkrane-mt-marker-en"


class MarkerBracketingMixin:
    """Bracketing mixin. Expects these dataclass fields:
    marker_repo, marker_device, noun_vocab_paths, protect_vocab_path,
    use_protect_list, _vocab, _marker, _protect, _nlp
    """

    # ---------- components ----------
    def _get_marker(self):
        if self._marker is None:
            from inference.np_marker import NounPhraseMarker
            self._marker = NounPhraseMarker(model_repo=self.marker_repo,
                                            device=self.marker_device).load()
        return self._marker

    def _get_protect(self):
        if self._protect is None:
            from inference.np_protect import ProtectListMarker
            path = self.protect_vocab_path or BUNDLED_PROTECT
            self._protect = ProtectListMarker(path).load() if os.path.exists(path) else None
            if self._protect is None:
                print("[nkrane] protect list not found at %s; running without it" % path)
        return self._protect

    def _get_nlp(self):
        """spaCy only backs the protect-list noun-position check."""
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
            try:
                self._nlp("Warming up the noun position parser.")
            except Exception:
                pass
        return self._nlp

    # ---------- vocabulary ----------
    def _load_vocab(self, path: str, min_count: int = 1) -> Set[str]:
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

    def prewarm(self):
        try:
            self._get_marker()
            if self.use_protect_list:
                # the protect rule needs a dependency parse; load it now so
                # the first request does not absorb the ~1s spaCy init
                self._get_nlp()
        except Exception as e:
            print("[nkrane] prewarm warning: %s" % e)

    # ---------- bracketing ----------
    def detect_noun_phrases(self, text: str) -> Tuple[str, List[str]]:
        """Bracket the noun phrases the marker model flags in `text`."""
        return self._get_marker().mark(text)

    def auto_bracket(self, text: str) -> Tuple[str, List[str]]:
        """Bracket terms the model has never seen as noun phrases.

        1. The marker model flags candidate noun phrases.
        2. Anything already in the training-data noun list is a term the model
           has translated before, so brackets are removed and it is translated
           normally.
        3. The protect list (nouns from external corpora absent from our list)
           is bracketed only when it appears in a noun position.
        """
        seen = self._vocab.get("en", set())

        result, phrases = self.detect_noun_phrases(text)
        bracketed: List[str] = []
        for phrase in phrases:
            if phrase.lower() not in seen:
                bracketed.append(phrase)
            else:
                result = result.replace("<%s>" % phrase, phrase)

        if self.use_protect_list:
            protect = self._get_protect()
            if protect:
                # Parse a copy with the bracket characters blanked out: the
                # tags perturb the dependency parse, which can hide a gerund
                # subject ("Beekeeping and <bee colonies>") from the noun rule.
                # Blanking preserves character offsets, and mark() still skips
                # existing bracket spans by their character ranges.
                parse_text = result.replace("<", " ").replace(">", " ")
                doc = self._get_nlp()(parse_text)
                result2, prot_phrases = protect.mark(result, doc)
                if prot_phrases:
                    result = result2
                    for ph in prot_phrases:
                        if ph.lower() not in seen:
                            bracketed.append(ph)
                        else:
                            result = result.replace("<%s>" % ph, ph)

        return result, sorted(set(bracketed))
