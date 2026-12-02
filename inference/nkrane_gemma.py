"""nkrane-gemma inference library.

Translation for Gemma-based Ghana NLP MT checkpoints, with automatic
bracketing of terminology the model was not trained on.

Two bracket policies for the OUTPUT:
  drop_tags=True  (default) -> angle brackets are removed from the output, so
                              bracketed terms surface as natural code-switched
                              English inside the Twi sentence.
  drop_tags=False           -> brackets are kept, so the caller can substitute
                              each bracketed span from their own dictionary.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Noun-phrase vocabulary bundled with the package. Users never need to point at
# a file; it is resolved relative to this module.
BUNDLED_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab", "nouns_en.txt")
BUNDLED_PROTECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab", "protect_nouns.tsv")

DIRECTIONS = ("en2tw", "tw2en")

TAG_RE = re.compile(r"<([^<>]+)>")


@dataclass
class NkraneTranslator:
    """Loads a nkrane-gemma checkpoint and translates with bracket control."""

    model_repo: str
    tokenizer_repo: Optional[str] = None
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    noun_vocab_paths: Optional[Dict[str, str]] = None   # None -> bundled vocabulary
    max_new_tokens: int = 128
    drop_tags: bool = True
    auto_bracket_directions: Tuple[str, ...] = ("en2tw",)
    protect_vocab_path: Optional[str] = BUNDLED_PROTECT   # bundled protect list
    use_protect_list: bool = True
    _detector: object = field(default=None, repr=False, init=False)
    _protect: object = field(default=None, repr=False, init=False)
    _model: object = field(default=None, repr=False, init=False)
    _tok: object = field(default=None, repr=False, init=False)
    _vocab: Dict[str, Set[str]] = field(default_factory=dict, repr=False, init=False)

    # ---------- setup ----------
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        repo = self.tokenizer_repo or self.model_repo
        self._tok = AutoTokenizer.from_pretrained(repo)
        if self._tok.pad_token_id is None:
            self._tok.pad_token = self._tok.eos_token
        dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float32
        # .to(device) instead of device_map: no accelerate dependency, and faster
        # startup on a single GPU.
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_repo, dtype=dtype,
            attn_implementation=self.attn_implementation)
        self._model.to(self.device)
        self._model.eval()
        paths = self.noun_vocab_paths or {"en": BUNDLED_VOCAB}
        self._vocab = {}
        for lang, path in paths.items():
            vocab = self._load_vocab(path)
            if not vocab and lang == "en" and path == BUNDLED_VOCAB:
                raise FileNotFoundError(
                    f"bundled noun vocabulary missing at {BUNDLED_VOCAB}; "
                    "reinstall the package or pass noun_vocab_paths explicitly")
            self._vocab[lang] = vocab
        self.bundled_vocab_path = paths.get("en")
        # pre-warm the detector and protect list so the first request does not
        # absorb the ~1s spaCy/model load
        try:
            self._get_detector()
            if self.use_protect_list:
                self._get_protect()
        except Exception as e:
            print(f"[nkrane] prewarm warning: {e}")
        return self

    def _get_detector(self):
        if self._detector is None:
            from inference.np_spacy import SpacyNounPhraseDetector
            self._detector = SpacyNounPhraseDetector().load()
        return self._detector

    def detect_noun_phrases(self, text: str) -> Tuple[str, List[str]]:
        """Bracket the real noun phrases in `text` (filtered spaCy chunks)."""
        return self._get_detector().mark(text)


    def _get_protect(self):
        if self._protect is None:
            from inference.np_protect import ProtectListMarker
            path = self.protect_vocab_path or BUNDLED_PROTECT
            self._protect = ProtectListMarker(path).load() if os.path.exists(path) else None
            if self._protect is None:
                print("[nkrane] protect list not found at %s; running without it" % path)
        return self._protect

    @staticmethod
    def _load_vocab(path: str, min_count: int = 1) -> Set[str]:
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

    @property
    def vocab(self) -> Dict[str, Set[str]]:
        return self._vocab

    # ---------- noun chunking / auto bracketing ----------


    def auto_bracket(self, text: str) -> Tuple[str, List[str]]:
        """Bracket the terms the model has never seen as noun phrases.

        Two sources of brackets, both driven by our training-data noun list
        (`inference/vocab/nouns_en.txt`):

          1. Noun phrases found in the input by the detector. If a phrase IS in
             our list the model has translated it before, so the brackets are
             removed and it is translated normally. If it is NOT in our list it
             stays bracketed and gets copied through.
          2. The protect list (nouns from external corpora that are absent from
             our list). These are bracketed only when they appear in a *noun
             position* in the sentence, so verbal uses are left alone.
        """
        seen = self._vocab.get("en", set())
        detector = self._get_detector()
        tidy, doc = detector.parse(text)

        # (1) detector phrases -> drop brackets for anything in our noun list
        result, phrases = detector.mark_doc(tidy, doc)
        bracketed: List[str] = []
        for phrase in phrases:
            if phrase.lower() not in seen:
                bracketed.append(phrase)
            else:
                result = result.replace("<%s>" % phrase, phrase)

        # (2) protect-list terms used as nouns
        if self.use_protect_list:
            protect = self._get_protect()
            if protect:
                result2, prot_phrases = protect.mark(result, doc)
                if prot_phrases:
                    result = result2
                    for ph in prot_phrases:
                        if ph.lower() not in seen:
                            bracketed.append(ph)

        return result, sorted(set(bracketed))

    # ---------- generation ----------
    def _prompt(self, text: str, direction: str) -> str:
        if direction == "en2tw":
            tag = "Translate the text to Twi: "
        elif direction == "tw2en":
            tag = "Translate the text to English: "
        else:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
        return f"<bos><start_of_turn>user\n{tag}{text}<end_of_turn>\n<start_of_turn>model\n"

    def translate(
        self,
        text: str,
        direction: str = "en2tw",
        glossary: Optional[Dict[str, str]] = None,
        auto_bracket: bool = True,
        drop_tags: Optional[bool] = None,
        max_new_tokens: Optional[int] = None,
        return_info: bool = False,
    ):
        """Translate text.

        glossary: source-span -> correct translation, applied to bracketed spans.
        auto_bracket: bracket unknown noun phrases before translating.
        drop_tags: override the instance default for this call.
        """
        import torch

        if self._model is None:
            raise RuntimeError("call .load() first")
        drop = self.drop_tags if drop_tags is None else drop_tags

        # Auto-bracketing needs real noun-phrase chunking, which we only have
        # for English. It is therefore enabled for en2tw only; for tw2en it is
        # skipped unless the caller explicitly supplies a vocabulary + direction.
        can_auto = auto_bracket and bool(self._vocab) and direction in self.auto_bracket_directions
        auto: List[str] = []
        if can_auto:
            text, auto = self.auto_bracket(text)

        prompt = self._prompt(text, direction)
        enc = self._tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            gen = self._model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                do_sample=False,
                pad_token_id=self._tok.pad_token_id,
                eos_token_id=self._tok.convert_tokens_to_ids("<end_of_turn>"),
            )
        raw = self._tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        bracketed_out = [m.group(1) for m in TAG_RE.finditer(raw)]
        out = raw
        if drop:
            out = TAG_RE.sub(lambda m: m.group(1), raw)
        elif glossary:
            for src, tgt in glossary.items():
                out = out.replace(f"<{src}>", tgt)

        if return_info:
            return {
                "translation": out,
                "raw": raw,
                "auto_bracketed": auto,
                "bracketed_in_output": bracketed_out,
                "dropped_tags": bool(drop),
                "direction": direction,
            }
        return out

    def translate_many(self, texts: Sequence[str], direction: str = "en2tw", **kw) -> List:
        return [self.translate(t, direction=direction, **kw) for t in texts]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="nkrane-gemma translator")
    ap.add_argument("--model", default="ghanaopenai/nkrane-gemma-twi-en")
    ap.add_argument("--direction", default="en2tw", choices=DIRECTIONS)
    ap.add_argument("--keep-tags", action="store_true",
                    help="keep <brackets> in the output (default: drop them)")
    ap.add_argument("--no-auto-bracket", action="store_true",
                    help="disable automatic bracketing of unseen terminology")
    ap.add_argument("--text", required=True)
    a = ap.parse_args()

    tr = NkraneTranslator(model_repo=a.model, drop_tags=not a.keep_tags).load()
    print(tr.translate(a.text, direction=a.direction,
                       auto_bracket=not a.no_auto_bracket, return_info=True))
