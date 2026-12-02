"""vLLM backend for nkrane-gemma models.

Same public surface as `nkrane_gemma.NkraneTranslator`, but generation runs
through vLLM's engine (paged attention + continuous batching) instead of a
plain HF `generate()` loop.

Drop-in replacement:

    from inference.vllm_translator import VllmTranslator as NkraneTranslator

Keep in mind the extra requirement: `pip install vllm`.

Note on vocabulary: this checkpoint ships an expanded tokenizer
(262,746 tokens vs Gemma-3's 262,144) and resized embeddings. vLLM sizes its
embedding table from the model config, so this works, but it is the one thing
worth smoke-testing against each new checkpoint.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

DIRECTIONS = ("en2tw", "tw2en")
TAG_RE = re.compile(r"<([^<>]+)>")

BUNDLED_VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab", "nouns_en.txt")


@dataclass
class VllmTranslator:
    """vLLM-backed translator with automatic bracketing of unseen terminology."""

    model_repo: str
    tokenizer_repo: Optional[str] = None
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 1024
    enforce_eager: bool = False
    # default holds bracket policy: True -> brackets removed from output
    drop_tags: bool = True
    auto_bracket_directions: Tuple[str, ...] = ("en2tw",)
    noun_vocab_paths: Optional[Dict[str, str]] = None
    max_new_tokens: int = 128
    _llm: object = field(default=None, repr=False, init=False)
    _tok: object = field(default=None, repr=False, init=False)
    _nlp: object = field(default=None, repr=False, init=False)
    _vocab: Dict[str, object] = field(default_factory=dict, repr=False, init=False)

    # ---------- setup ----------
    def load(self):
        from transformers import AutoTokenizer
        from vllm import LLM

        repo = self.tokenizer_repo or self.model_repo
        self._tok = AutoTokenizer.from_pretrained(repo)
        if self._tok.pad_token_id is None:
            self._tok.pad_token = self._tok.eos_token

        paths = self.noun_vocab_paths or {"en": BUNDLED_VOCAB}
        self._vocab = {lang: self._load_vocab(p) for lang, p in paths.items()}

        self._llm = LLM(
            model=self.model_repo,
            tokenizer=repo,
            dtype=self.dtype,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            enforce_eager=self.enforce_eager,
            trust_remote_code=False,
        )
        return self

    @staticmethod
    def _load_vocab(path: str, min_count: int = 3):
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

    # ---------- noun phrases / auto bracketing ----------
    def _get_nlp(self):
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        return self._nlp

    def noun_phrases(self, text: str, max_words: int = 5) -> List[str]:
        nlp = self._get_nlp()
        out = []
        for nc in nlp(text).noun_chunks:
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
        seen = self._vocab.get("en", set())
        bracketed: List[str] = []

        def repl(m: "re.Match") -> str:
            term = m.group(1)
            if term.lower() in seen:
                return m.group(0)
            bracketed.append(term)
            return m.group(0)

        text = TAG_RE.sub(repl, text)
        for phrase in self.noun_phrases(text):
            core = phrase.strip("<>").strip()
            if not core or core.lower() in seen:
                continue
            if f"<{core}>" in text:
                continue
            pat = re.compile(r"(?<![\w<>])" + re.escape(core) + r"(?![\w<>])")
            if pat.search(text):
                text = pat.sub(f"<{core}>", text, count=1)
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
        if self._llm is None:
            raise RuntimeError("call .load() first")
        from vllm import SamplingParams

        drop = self.drop_tags if drop_tags is None else drop_tags
        can_auto = auto_bracket and bool(self._vocab) and direction in self.auto_bracket_directions
        auto: List[str] = []
        if can_auto:
            text, auto = self.auto_bracket(text)

        prompt = self._prompt(text, direction)
        n = int(max_new_tokens or self.max_new_tokens)

        params = SamplingParams(
            max_tokens=n,
            temperature=0.0,          # greedy
            stop=["<end_of_turn>"],
            ignore_eos=False,
        )
        out = self._llm.generate(prompts=[prompt], sampling_params=params)[0]
        raw = out.outputs[0].text.strip()

        bracketed_out = [m.group(1) for m in TAG_RE.finditer(raw)]
        result = raw
        if drop:
            result = TAG_RE.sub(lambda m: m.group(1), raw)
        elif glossary:
            for src, tgt in glossary.items():
                result = result.replace(f"<{src}>", tgt)

        if return_info:
            return {
                "translation": result,
                "raw": raw,
                "auto_bracketed": auto,
                "bracketed_in_output": bracketed_out,
                "dropped_tags": bool(drop),
                "direction": direction,
            }
        return result

    def translate_many(self, texts: Sequence[str], direction: str = "en2tw", **kw) -> List:
        """Batch several sentences in one vLLM engine call."""
        if self._llm is None:
            raise RuntimeError("call .load() first")
        from vllm import SamplingParams

        can_auto = bool(self._vocab) and direction in self.auto_bracket_directions
        prepared, autos = [], []
        for t in texts:
            if can_auto:
                t, a = self.auto_bracket(t)
                autos.append(a)
            else:
                autos.append([])
            prepared.append(self._prompt(t, direction))

        params = SamplingParams(
            max_tokens=int(kw.pop("max_new_tokens", self.max_new_tokens)),
            temperature=0.0,
            stop=["<end_of_turn>"],
        )
        outs = self._llm.generate(prompts=prepared, sampling_params=params)
        raws = [o.outputs[0].text.strip() for o in outs]
        drop = kw.pop("drop_tags", self.drop_tags)
        results = []
        for raw in raws:
            results.append(TAG_RE.sub(lambda m: m.group(1), raw) if drop else raw)
        if kw.get("return_info"):
            return {
                "translations": results,
                "raw": raws,
                "auto_bracketed": autos,
                "direction": direction,
            }
        return results