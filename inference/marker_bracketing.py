"""Bracketing with the marker model as the noun-phrase detector.

`ghanaopenai/nkrane-mt-marker-en` detects the candidate noun phrases. spaCy is
used for exactly one thing: the dependency parse behind the protect-list
noun-position rule, and it is loaded lazily only when that rule runs.
"""
from __future__ import annotations

import difflib
import os
import re
from typing import Dict, List, Set, Tuple

_TAG_RE = re.compile(r"<([^<>]+)>")

# entity types worth freezing verbatim; NORP/LANGUAGE ("Ghanaian", "English")
# are excluded because the model translates those well and should keep doing so
ENTITY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "FAC", "PRODUCT", "EVENT",
                 "WORK_OF_ART", "LAW"}
_TITLE_CONNECTORS = {"of", "the", "and", "de", "la", "for"}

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
        """spaCy backs the protect-list noun-position check and the named
        entity bracketing pass, so the tagger/NER stay enabled."""
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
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

        result, bracketed = self._bracket_named_entities(result, bracketed)
        return result, sorted(set(bracketed))

    # ---------- named-entity bracketing ----------
    @staticmethod
    def _run_span(run) -> List[Tuple[int, int]]:
        """Char span of a run of capitalized tokens (connectors trimmed)."""
        toks = list(run)
        while toks and toks[-1].lower_ in _TITLE_CONNECTORS:
            toks.pop()
        while toks and toks[0].lower_ in _TITLE_CONNECTORS:
            toks.pop(0)
        if not toks:
            return []
        # a single capitalized token that opens a sentence is ambiguous
        # ("Where can I ..."); real sentence-initial names are caught by NER
        if len(toks) == 1 and toks[0].is_sent_start:
            return []
        return [(toks[0].idx, toks[-1].idx + len(toks[-1].text))]

    def _bracket_named_entities(self, result: str,
                                phrases: List[str]) -> Tuple[str, List[str]]:
        """Bracket named entities (spaCy NER + capitalized runs) that are not
        already inside <...>, so the model copies them instead of translating
        (it mangles e.g. 'John Mahama' into 'John Mahamra')."""
        if not result or not result.strip():
            return result, phrases
        nlp = self._get_nlp()
        parse_text = result.replace("<", " ").replace(">", " ")
        doc = nlp(parse_text)
        spans: List[Tuple[int, int]] = []
        for ent in doc.ents:
            if ent.label_ in ENTITY_LABELS:
                spans.append((ent.start_char, ent.end_char))
        run: List = []
        for tok in doc:
            is_name_tok = (tok.is_alpha and tok.is_title and len(tok.text) > 1
                           and tok.lower_ != "i")
            if is_name_tok:
                if run and tok.i != run[-1].i + 1:
                    spans.extend(self._run_span(run))
                    run = []
                run.append(tok)
            elif run and tok.lower_ in _TITLE_CONNECTORS and tok.i == run[-1].i + 1:
                run.append(tok)
            else:
                if run:
                    spans.extend(self._run_span(run))
                    run = []
        if run:
            spans.extend(self._run_span(run))
        if not spans:
            return result, phrases
        spans.sort()
        merged: List[Tuple[int, int]] = []
        for s, e in spans:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        tag_spans = [(m.start(), m.end()) for m in _TAG_RE.finditer(result)]
        added = list(phrases)
        for s, e in reversed(merged):
            if any(s < te and ts < e for ts, te in tag_spans):
                continue
            span_text = result[s:e].strip()
            if not span_text:
                continue
            result = result[:s] + "<" + result[s:e] + ">" + result[e:]
            added.append(span_text)
        return result, added

    # ---------- output repair ----------
    @staticmethod
    def repair_tags(raw: str, phrases) -> str:
        """Normalize the contents of <...> spans to the exact protected phrases
        (the model can mangle a copied entity, e.g. 'John Mahamra'); the tags
        themselves are kept, so drop_tags/glossary logic still applies."""
        phrases = list(phrases or [])
        if not phrases:
            return raw
        phrase_set = set(phrases)

        def fix(m):
            c = m.group(1)
            if c in phrase_set:
                return m.group(0)
            cand = difflib.get_close_matches(c, phrases, n=1, cutoff=0.72)
            return "<%s>" % cand[0] if cand else m.group(0)

        return _TAG_RE.sub(fix, raw)
