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
    _nlp: object = field(default=None, repr=False, init=False)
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
        return self

    @staticmethod
    def _load_vocab(path: str) -> Set[str]:
        out = set()
        with open(path, encoding="utf-8") as f:
            for line in f:
                term = line.split("\t")[0].strip().lower()
                if term:
                    out.add(term)
        return out

    @property
    def vocab(self) -> Dict[str, Set[str]]:
        return self._vocab

    # ---------- noun chunking / auto bracketing ----------
    def _get_nlp(self):
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        return self._nlp

    def noun_phrases(self, text: str, max_words: int = 5) -> List[str]:
        """English noun phrases with determiners stripped.

        Uses a spaCy English parser. There is no reliable Twi parser available,
        so noun-phrase detection is only trustworthy on English input.
        """
        nlp = self._get_nlp()
        doc = nlp(text)
        out = []
        for nc in doc.noun_chunks:
            toks = list(nc)
            i = 0
            while i < len(toks) and (toks[i].pos_ == "DET"
                                    or toks[i].text.lower() in {"of", "the", "a", "an", "and", "or"}):
                i += 1
            if i >= len(toks):
                continue
            phrase = " ".join(t.text for t in toks[i:]).strip()
            if phrase and len(phrase.split()) <= max_words:
                out.append(phrase)
        return out

    def auto_bracket(self, text: str) -> Tuple[str, List[str]]:
        """Brackets English noun phrases that are NOT in the training vocabulary."""
        seen_vocab = self._vocab.get("en", set())
        bracketed: List[str] = []

        def repl(m: re.Match) -> str:
            term = m.group(1)
            if term.lower() in seen_vocab:
                return m.group(0)          # already bracketed and known -> leave
            bracketed.append(term)
            return m.group(0)

        # protect existing brackets first
        text = TAG_RE.sub(repl, text)

        for phrase in self.noun_phrases(text):
            core = phrase.strip("<>").strip()
            if not core or core.lower() in seen_vocab:
                continue
            if f"<{core}>" in text:
                continue
            pattern = re.compile(r"(?<![\w<>])" + re.escape(core) + r"(?![\w<>])")
            if pattern.search(text):
                text = pattern.sub(f"<{core}>", text, count=1)
                bracketed.append(core)
        return text, sorted(set(bracketed))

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
