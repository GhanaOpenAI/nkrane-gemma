"""vLLM backend for nkrane-gemma models.

Same public surface as `nkrane_gemma.NkraneTranslator`, but generation runs
through vLLM's engine (paged attention + continuous batching) instead of a
plain HF `generate()` loop. Bracketing is inherited from `BracketingMixin`, so
the two backends cannot drift apart.

Verified working pins (H200, driver 12080 / CUDA 12.8):
    vllm==0.11.0 torch==2.8.0 transformers==4.57.1
Newer vLLM requires torch>=2.13 / CUDA 13, which this driver cannot run, and
transformers 5.x drops `all_special_tokens_extended` that vLLM 0.11 needs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from inference.marker_bracketing import (BUNDLED_PROTECT, BUNDLED_VOCAB,
                                        DEFAULT_MARKER, MarkerBracketingMixin)

DIRECTIONS = ("en2tw", "tw2en")

# ghanaopenai/nkrane-gemma-twi-en ships rope_theta absent and rope_scaling
# null; vLLM's ModelConfig validation rejects the null. Restoring the base
# model's rope_theta (1000000) and keeping rope_scaling unset is the minimal
# override that lets Gemma3ForCausalLM load.
HF_OVERRIDES = {"rope_theta": 1000000, "rope_scaling": None}


@dataclass
class VllmTranslator(MarkerBracketingMixin):
    """vLLM-backed translator with the same auto-bracketing behaviour."""

    model_repo: str
    tokenizer_repo: Optional[str] = None
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 1024
    enforce_eager: bool = False
    drop_tags: bool = True
    auto_bracket_directions: Tuple[str, ...] = ("en2tw",)
    noun_vocab_paths: Optional[Dict[str, str]] = None
    protect_vocab_path: Optional[str] = BUNDLED_PROTECT
    use_protect_list: bool = True
    max_new_tokens: int = 192
    _llm: object = field(default=None, repr=False, init=False)
    _tok: object = field(default=None, repr=False, init=False)
    _vocab: Dict[str, object] = field(default_factory=dict, repr=False, init=False)
    marker_repo: str = DEFAULT_MARKER
    marker_device: str = "cuda:0"
    _marker: object = field(default=None, repr=False, init=False)
    _nlp: object = field(default=None, repr=False, init=False)
    _protect: object = field(default=None, repr=False, init=False)

    def load(self):
        from transformers import AutoTokenizer
        from vllm import LLM

        repo = self.tokenizer_repo or self.model_repo
        self._tok = AutoTokenizer.from_pretrained(repo)
        if self._tok.pad_token_id is None:
            self._tok.pad_token = self._tok.eos_token
        self._vocab = self._load_vocab_paths()
        self._llm = LLM(
            model=self.model_repo,
            tokenizer=repo,
            dtype=self.dtype,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            enforce_eager=self.enforce_eager,
            hf_overrides=dict(HF_OVERRIDES),
        )
        self.prewarm()
        return self

    def _prompt(self, text: str, direction: str) -> str:
        if direction == "en2tw":
            tag = "Translate the text to Twi: "
        elif direction == "tw2en":
            tag = "Translate the text to English: "
        else:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
        return f"<bos><start_of_turn>user\n{tag}{text}<end_of_turn>\n<start_of_turn>model\n"

    def _raw(self, prompts: List[str], max_new_tokens: int) -> List[str]:
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=int(max_new_tokens),
                                temperature=0.0,
                                stop=["<end_of_turn>"])
        outs = self._llm.generate(prompts=prompts, sampling_params=params)
        return [o.outputs[0].text.strip() for o in outs]

    def translate(self, text: str, direction: str = "en2tw", glossary=None,
                  auto_bracket: bool = True, drop_tags=None,
                  max_new_tokens=None, return_info=False):
        if self._llm is None:
            raise RuntimeError("call .load() first")
        drop = self.drop_tags if drop_tags is None else drop_tags
        can_auto = (auto_bracket and bool(self._vocab)
                    and direction in self.auto_bracket_directions)
        auto: List[str] = []
        if can_auto:
            text, auto = self.auto_bracket(text)
        raw = self._raw([self._prompt(text, direction)],
                        int(max_new_tokens or self.max_new_tokens))[0]
        # force protected entities through byte-exact before tag handling
        raw = self.repair_tags(raw, auto)
        bracketed_out = [m.group(1) for m in __import__("re").finditer(r"<([^<>]+)>", raw)]
        out = raw
        if drop:
            import re
            out = re.sub(r"<([^<>]+)>", lambda m: m.group(1), raw)
        elif glossary:
            for src, tgt in glossary.items():
                out = out.replace(f"<{src}>", tgt)
        if return_info:
            return {"translation": out, "raw": raw, "auto_bracketed": auto,
                    "bracketed_in_output": bracketed_out,
                    "dropped_tags": bool(drop), "direction": direction}
        return out

    def translate_many(self, texts: Sequence[str], direction: str = "en2tw", **kw) -> List:
        """Batch several sentences in one vLLM engine call."""
        if self._llm is None:
            raise RuntimeError("call .load() first")
        drop = kw.pop("drop_tags", self.drop_tags)
        prepared, autos = [], []
        for t in texts:
            if bool(self._vocab) and direction in self.auto_bracket_directions:
                t, a = self.auto_bracket(t)
                autos.append(a)
            else:
                autos.append([])
            prepared.append(self._prompt(t, direction))
        raws = self._raw(prepared, int(kw.pop("max_new_tokens", self.max_new_tokens)))
        raws = [self.repair_tags(r, a) for r, a in zip(raws, autos)]
        if kw.get("return_info"):
            return {"translations": [self._strip(r) if drop else r for r in raws],
                    "raw": raws, "auto_bracketed": autos, "direction": direction}
        return [self._strip(r) if drop else r for r in raws]

    @staticmethod
    def _strip(raw: str) -> str:
        import re
        return re.sub(r"<([^<>]+)>", lambda m: m.group(1), raw)