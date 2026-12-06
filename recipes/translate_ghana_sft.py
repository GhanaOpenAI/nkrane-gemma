#!/usr/bin/env python3
"""Translate ghanaopenai/ghana-sft-en (train shards) en->tw with nkrane-gemma.

Output dataset: ghanaopenai/ghana-sft-tw

- Only `train-*.parquet` files are translated (test-* is never touched).
- Only `messages` content is translated; `conversations` is derived from the
  translated messages (verified 1:1 with the source), every other column is
  copied verbatim.
- Structured content is NEVER sent to the model: tool-call blocks, fenced
  code, markdown tables, LaTeX math, inline code, URLs, known HTML tags and
  {placeholders} are protected spans. Within natural-language lines, markdown
  list/heading markers are detached so formatting survives byte-exactly.
- Unknown entities are protected with the repo's marker + protect-list
  pipeline (auto_bracket), then tags are dropped from the output.
- Checkpoints: 2000-row part files under out/, uploaded every 30 min to
  `_parts/` (outside the data/ config glob); finished shards are consolidated
  to `data/<subset>/<file>` so the dataset loads progressively.
- Resumable via progress.json (local + uploaded).
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from inference.marker_bracketing import MarkerBracketingMixin

SRC_REPO = "ghanaopenai/ghana-sft-en"
DST_REPO = "ghanaopenai/ghana-sft-tw"
WORK = Path("/mnt/volume_d2wey28/projects/nkrane-gemma/ghana-sft-tw")

CHECKPOINT_ROWS = 2000
CHECKPOINT_SECS = 1800
BATCH_TOKENS = 32768
BLOCK_ROWS = 1024       # rows gathered per translation block (vLLM batching)
MAX_NEW_TOKENS = 192
JOB_CHARS = 700          # max NL chars per translation job
MODEL_REPO = "ghanaopenai/nkrane-gemma-twi-en"
MODEL_REPO_MARKER = "ghanaopenai/nkrane-mt-marker-en"

ROLE_OUT = {"system": "system", "user": "human", "assistant": "gpt", "tool": "tool"}

TAG_RE = re.compile(r"<([^<>]+)>")

# ---------------- protected-span patterns (priority order) ----------------
PROTECT_PATTERNS = [
    re.compile(r"<tool_call>.*?</tool_call>", re.S),                                        # tool calls
    re.compile(r"```.*?```|```[^\n]*\Z", re.S),                        # fenced code
    re.compile(r"(?m)^[^\S\n]*\|.*\|[^\S\n]*$(?:\n[^\S\n]*\|.*\|[^\S\n]*$)*"),  # md tables
    re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\\begin\{[a-zA-Z*]+\}.*?\\end\{[a-zA-Z*]+\}", re.S),  # math
    re.compile(r"`[^`\n]+`"),                                          # inline code
    re.compile(r"\$(?!\d[\d,.]*\s?(?:million|billion|thousand|trillion|per|each|a|an)\b)[^$\n]{1,150}?\$"),  # $math$ (not $price$)
    re.compile(r"https?://[^\s)<>\]\"]+"),                             # URLs
    re.compile(r"</?(?:div|span|p|br|hr|img|a|b|i|em|strong|u|ul|ol|li|table|thead|tbody|tr|td|th|code|pre|sub|sup|h[1-6]|blockquote)\b[^<>]*>"),  # html
    re.compile(r"\{\{[^{}]*\}\}|\{[A-Za-z_][A-Za-z0-9_]*\}|%[sdf]|\{0\}"),  # placeholders
]
LEAD_MARK_RE = re.compile(r"^([^\S\n]{0,6}(?:[-*+•]\s+|\d{1,3}[.)]\s+|#{1,6}\s+|>\s*))")
TRAIL_BOLD_RE = re.compile(r"(\s*\*{1,3}|\s*_{1,3})$")
JSON_LINE_RE = re.compile(r"^\s*[\[{].*[\]}]\s*$", re.S)

MIN_ALPHA = 2


def _alpha_count(s: str) -> int:
    return sum(1 for ch in s if ch.isalpha())


def _is_proper(phrase: str) -> bool:
    """True when every word in the phrase is capitalized (person/place name)."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", phrase)
    return bool(words) and all(w[0].isupper() for w in words)


def split_structure(text: str) -> List[Tuple[str, str]]:
    """Split text into ('S', protected) and ('N', natural-language) chunks."""
    spans: List[Tuple[int, int]] = []
    for rx in PROTECT_PATTERNS:
        for m in rx.finditer(text):
            s, e = m.start(), m.end()
            if any(s < e2 and s2 < e for s2, e2 in spans):
                continue
            spans.append((s, e))
    spans.sort()
    out: List[Tuple[str, str]] = []
    pos = 0
    for s, e in spans:
        if s > pos:
            out.append(("N", text[pos:s]))
        out.append(("S", text[s:e]))
        pos = e
    if pos < len(text):
        out.append(("N", text[pos:]))
    return [(k, c) for k, c in out if c]


def _is_jsonish(chunk: str) -> bool:
    t = chunk.strip()
    if not t or t[0] not in "[{":
        return False
    try:
        json.loads(t)
        return True
    except Exception:
        return False


def refine_nl_chunk(chunk: str) -> List[Tuple[str, str]]:
    """Further split a natural-language chunk: JSON lines stay protected,
    markdown lead markers are detached, bold trails detached."""
    parts: List[Tuple[str, str]] = []
    pos = 0
    for m in re.finditer(r"[^\n]+\n?", chunk):
        line = m.group(0)
        if _is_jsonish(line) or (_alpha_count(line) < MIN_ALPHA and line.strip()):
            parts.append(("S", line))
            continue
        lead = LEAD_MARK_RE.match(line)
        body = line
        if lead:
            parts.append(("S", lead.group(1)))
            body = line[lead.end():]
        # detach a trailing bold/italic marker that wraps nothing (e.g. "text.**")
        trail = TRAIL_BOLD_RE.search(body)
        if trail and trail.start() < len(body.rstrip()) and body[: trail.start()].strip():
            core, tail = body[: trail.start()], body[trail.start():]
        else:
            core, tail = body, ""
        if core:
            parts.append(("N", core))
        if tail:
            parts.append(("S", tail))
        pos = m.end()
    if pos < len(chunk):
        parts.append(("N", chunk[pos:]))
    return [(k, c) for k, c in parts if c]


def segment_content(text: str) -> List[Tuple[str, str]]:
    """Full segmentation of one message content."""
    out: List[Tuple[str, str]] = []
    for kind, chunk in split_structure(text):
        if kind == "S":
            out.append(("S", chunk))
        else:
            out.extend(refine_nl_chunk(chunk))
    # merge adjacent same-kind chunks and pack long N runs by sentence
    merged: List[Tuple[str, str]] = []
    for kind, chunk in out:
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + chunk)
        else:
            merged.append((kind, chunk))
    final: List[Tuple[str, str]] = []
    for kind, chunk in merged:
        if kind == "N" and len(chunk) > JOB_CHARS:
            final.extend(("N", s) for s in _pack_sentences(chunk))
        else:
            final.append((kind, chunk))
    return final


def _pack_sentences(chunk: str) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+", chunk)
    packs, cur = [], ""
    for s in sents:
        if cur and len(cur) + 1 + len(s) > JOB_CHARS:
            packs.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        packs.append(cur)
    # hard-split any pack still over JOB_CHARS (single huge "sentence")
    out = []
    for p in packs:
        while len(p) > JOB_CHARS:
            cut = p.rfind(" ", JOB_CHARS // 2, JOB_CHARS)
            if cut <= 0:
                cut = JOB_CHARS
            out.append(p[:cut])
            p = p[cut:].lstrip()
        out.append(p)
    return out


def _merge_types(t1, t2):
    """Union of two Arrow types: list/struct children merge by name, message
    lists gain each other's fields, primitives keep the first."""
    if t1 is None or t2 is None:
        return t1 or t2
    if t1 == t2:
        return t1
    if pa.types.is_list(t1) and pa.types.is_list(t2):
        return pa.list_(_merge_types(t1.field(0).type, t2.field(0).type))
    if pa.types.is_struct(t1) and pa.types.is_struct(t2):
        names = [f.name for f in t1]
        types = [f.type for f in t1]
        for f in t2:
            if f.name in names:
                i = names.index(f.name)
                types[i] = _merge_types(types[i], f.type)
            else:
                names.append(f.name)
                types.append(f.type)
        return pa.struct([pa.field(n, t, nullable=True) for n, t in zip(names, types)])
    return t1


def build_union_schema(files: List[str], src_dir: Path, hf_hub_download) -> "pa.Schema":
    """One output schema for every shard: union of the source subsets'
    columns (ghana_chat first for stable order) plus messages_en/
    conversations_en. Absent fields stay null, so the HF viewer loads
    heterogeneous subsets as a single split."""
    subsets: Dict[str, str] = {}
    for rel in files:
        subsets.setdefault(rel.split("/")[1], rel)
    names = sorted(subsets)
    if "ghana_chat" in names:
        names = ["ghana_chat"] + [n for n in names if n != "ghana_chat"]
    fields: List[Tuple[str, object]] = []
    for d in names:
        rel = subsets[d]
        if not (src_dir / rel).exists():
            hf_hub_download(repo_id=SRC_REPO, repo_type="dataset", filename=rel,
                            local_dir=str(src_dir))
        sch = pq.ParquetFile(src_dir / rel).schema_arrow
        for f in sch:
            existing = [n for n, _ in fields]
            if f.name in existing:
                i = existing.index(f.name)
                fields[i] = (f.name, _merge_types(fields[i][1], f.type))
            else:
                fields.append((f.name, f.type))
    types = dict(fields)
    # final schema: identity/provenance + training turns (Twi) + parallel English
    keep = ["id", "source", "subset", "messages", "messages_en"]
    msg_t = types["messages"]
    out = [(n, msg_t if n == "messages_en" else types.get(n, pa.string()))
           for n in keep]
    return pa.schema([pa.field(n, t, nullable=True) for n, t in out])


def normalize_to_schema(tbl: "pa.Table", out_schema: "pa.Schema") -> "pa.Table":
    """Project any table (old per-subset schema or union) onto out_schema."""
    if tbl.schema.equals(out_schema):
        return tbl
    try:
        return tbl.cast(out_schema)
    except Exception:
        rows = [{n: r.get(n) for n in out_schema.names} for r in tbl.to_pylist()]
        return pa.Table.from_pylist(rows, schema=out_schema)


def restore_inputs(tbl: "pa.Table") -> Tuple["pa.Table", int]:
    """Inputs stay English: non-assistant message contents are restored from
    `messages_en` (system/user/tool turns; reasoning_content is a message
    field we never translate). Assistant turns keep their Twi translation."""
    if "messages_en" not in tbl.column_names:
        return tbl, 0
    msgs = tbl.column("messages").to_pylist()
    en = tbl.column("messages_en").to_pylist()
    changed = 0
    for m, me in zip(msgs, en):
        for j in range(min(len(m), len(me or []))):
            if (m[j].get("role") != "assistant"
                    and me[j].get("content") != m[j].get("content")):
                m[j]["content"] = me[j].get("content")
                changed += 1
    if changed:
        tbl = tbl.set_column(tbl.column_names.index("messages"), "messages",
                              pa.array(msgs, type=tbl.schema.field("messages").type))
    return tbl, changed


class _BracketOnly(MarkerBracketingMixin):
    """auto_bracket without the Gemma model: marker + protect list + spaCy only.
    Used by bracket worker processes (cheap enough to run several in parallel)."""

    def __init__(self):
        from inference.marker_bracketing import BUNDLED_PROTECT

        self.marker_repo = MODEL_REPO_MARKER
        self.marker_device = "cuda:0"
        self.noun_vocab_paths = None
        self.protect_vocab_path = BUNDLED_PROTECT
        self.use_protect_list = True
        self._marker = None
        self._protect = None
        self._nlp = None
        self._vocab = self._load_vocab_paths()


_WORKER = None
_BRACKET_POOL = None
_POOL_WORKERS = 0


def _init_bracket_worker() -> None:
    global _WORKER
    _WORKER = _BracketOnly()


def _bracket_one(text: str):
    if _alpha_count(text) < MIN_ALPHA:
        return (text, [])
    return _WORKER.auto_bracket(text)


def get_bracket_pool(workers: int):
    global _BRACKET_POOL
    if _BRACKET_POOL is None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")   # fork would corrupt the parent's CUDA state
        _BRACKET_POOL = ctx.Pool(processes=workers, initializer=_init_bracket_worker)
    return _BRACKET_POOL


class Translator:
    """Batched en->tw generation with the nkrane prompt + auto-bracketing.

    engine="vllm" runs generation through the repo's VllmTranslator (continuous
    batching, production backend); engine="hf" uses the NkraneTranslator
    generate() loop."""

    def __init__(self, max_new: int = MAX_NEW_TOKENS, engine: str = "vllm"):
        import torch

        self.torch = torch
        self.engine = engine
        torch.backends.cuda.matmul.allow_tf32 = True
        if engine == "vllm":
            from inference.vllm_translator import VllmTranslator

            self.tr = VllmTranslator(model_repo=MODEL_REPO, drop_tags=True,
                                     max_model_len=3072,
                                     gpu_memory_utilization=0.80)
            self.tr.load()      # vllm engine + marker + protect list + spaCy
            self.tok = self.tr._tok
            self.model = None
        else:
            from inference.nkrane_gemma import NkraneTranslator

            self.tr = NkraneTranslator(model_repo=MODEL_REPO, drop_tags=True)
            self.tr.load()      # model + marker + protect list + spaCy
            self.tok = self.tr._tok
            self.model = self.tr._model
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token
            self.tok.padding_side = "left"
        self.eos = self.tok.convert_tokens_to_ids("<end_of_turn>")
        self.max_new = max_new
        self.prefix = "<bos><start_of_turn>user\nTranslate the text to Twi: "
        self.suffix = "<end_of_turn>\n<start_of_turn>model\n"
        # exact-string translation cache (greedy decoding is deterministic)
        self.cache: Dict[str, str] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.tags_repaired = 0
        self.cache_cap = 8_000_000
        self.t_bracket = 0.0
        self.t_generate = 0.0

    @staticmethod
    def _rebracket_proper(result: str, phrase: str) -> str:
        """(unused; kept for reference) wrap `phrase` where not already
        inside an existing <...> span."""
        tag_spans = [(m.start(), m.end()) for m in re.finditer(r"<[^<>]+>", result)]
        hits = [m.start() for m in re.finditer(re.escape(phrase), result)]
        for s in reversed(hits):
            e = s + len(phrase)
            if any(s < te and ts < e for ts, te in tag_spans):
                continue
            result = result[:s] + "<" + phrase + ">" + result[e:]
            tag_spans.append((s, e))
        return result

    def _repair_tags(self, raw: str, phrases: List[str]) -> str:
        """Normalize <...> contents to the exact protected phrases via the
        shared repo logic, then drop the tags. Any angle brackets left after
        detagging are unpaired model artifacts and are stripped."""
        before = TAG_RE.findall(raw)
        fixed = self.tr.repair_tags(raw, phrases)
        after = TAG_RE.findall(fixed)
        self.tags_repaired += sum(1 for a, b in zip(before, after) if a != b)
        out = TAG_RE.sub(lambda m: m.group(1), fixed)
        return out.replace("<", "").replace(">", "").strip()

    def _bracket_pairs(self, texts: List[str]):
        """auto_bracket for every text, optionally via the worker pool."""
        t0 = time.time()
        if _POOL_WORKERS > 0 and len(texts) > 1:
            pool = get_bracket_pool(_POOL_WORKERS)
            out = pool.map(_bracket_one, texts, chunksize=16)
        else:
            out = [self.tr.auto_bracket(t) if _alpha_count(t) >= MIN_ALPHA else (t, [])
                   for t in texts]
        self.t_bracket += time.time() - t0
        return out

    def _generate(self, texts: List[str]) -> List[str]:
        if self.engine == "vllm":
            return self._generate_vllm(texts)
        torch = self.torch
        n = len(texts)
        pairs = self._bracket_pairs(texts)
        bracketed = [p[0] for p in pairs]
        phrases = [p[1] for p in pairs]
        prompts = [f"{self.prefix}{b}{self.suffix}" for b in bracketed]
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(self.model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = self.model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=self.max_new,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.eos,
            )
        outs = []
        retry_idx = []
        for i in range(n):
            gen_len = gen.shape[1] - in_len
            if gen_len >= self.max_new:        # likely truncated -> retry bigger
                retry_idx.append(i)
            outs.append(self.tok.decode(gen[i][in_len:], skip_special_tokens=True))
        if retry_idx:
            enc2 = self.tok([prompts[i] for i in retry_idx], return_tensors="pt",
                            padding=True, add_special_tokens=False).to(self.model.device)
            in2 = enc2["input_ids"].shape[1]
            with torch.no_grad():
                gen2 = self.model.generate(
                    input_ids=enc2["input_ids"], attention_mask=enc2["attention_mask"],
                    max_new_tokens=self.max_new * 3, do_sample=False,
                    pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos)
            for k, i in enumerate(retry_idx):
                outs[i] = self.tok.decode(gen2[k][in2:], skip_special_tokens=True)
        fixed = [self._repair_tags(raw, phr) for raw, phr in zip(outs, phrases)]
        return [f or t for f, t in zip(fixed, texts)]

    def _generate_vllm(self, texts: List[str]) -> List[str]:
        from vllm import SamplingParams

        pairs = self._bracket_pairs(texts)
        bracketed = [p[0] for p in pairs]
        phrases = [p[1] for p in pairs]
        prompts = [f"{self.prefix}{b}{self.suffix}" for b in bracketed]

        def run(prs: List[str], budget: int):
            params = SamplingParams(max_tokens=budget, temperature=0.0,
                                    stop=["<end_of_turn>"])
            return self.tr._llm.generate(prs, params, use_tqdm=False)

        t0 = time.time()
        outs = run(prompts, self.max_new)
        self.t_generate += time.time() - t0
        raws = [o.outputs[0].text for o in outs]
        retry_idx = [i for i, o in enumerate(outs)
                     if o.outputs[0].finish_reason == "length"]
        if retry_idx:
            outs2 = run([prompts[i] for i in retry_idx], self.max_new * 3)
            for k, i in enumerate(retry_idx):
                raws[i] = outs2[k].outputs[0].text
        fixed = [self._repair_tags(raw, phr) for raw, phr in zip(raws, phrases)]
        return [f or t for f, t in zip(fixed, texts)]

    def translate_batch(self, texts: List[str]) -> List[str]:
        """Translate a list of NL strings; returns same-length list.
        Deduplicates via an exact-string cache before hitting the GPU."""
        n = len(texts)
        if n == 0:
            return []
        results: List[Optional[str]] = [None] * n
        miss_texts: List[str] = []
        miss_pos: Dict[str, int] = {}
        slot_of = [-1] * n
        for i, t in enumerate(texts):
            if t in self.cache:
                results[i] = self.cache[t]
                continue
            if t not in miss_pos:
                miss_pos[t] = len(miss_texts)
                miss_texts.append(t)
            slot_of[i] = miss_pos[t]
        if miss_texts:
            if self.engine == "vllm":
                # vLLM batches continuously; feed it big prompt lists
                translated: List[str] = []
                for k in range(0, len(miss_texts), 2048):
                    translated.extend(self._generate(miss_texts[k:k + 2048]))
            else:
                # HF static batching: pack by a token budget, sorted by length
                order = sorted(range(len(miss_texts)), key=lambda i: len(miss_texts[i]))
                translated = [""] * len(miss_texts)
                batch: List[int] = []
                budget = 0
                for i in order:
                    est = max(8, len(miss_texts[i]) // 3) + 40
                    if batch and budget + est > BATCH_TOKENS:
                        res = self._generate([miss_texts[j] for j in batch])
                        for j, res_txt in zip(batch, res):
                            translated[j] = res_txt
                        batch, budget = [], 0
                    batch.append(i)
                    budget += est
                if batch:
                    res = self._generate([miss_texts[j] for j in batch])
                    for j, res_txt in zip(batch, res):
                        translated[j] = res_txt
            if len(self.cache) < self.cache_cap:
                for t, r in zip(miss_texts, translated):
                    self.cache[t] = r
            for i in range(n):
                if slot_of[i] >= 0:
                    results[i] = self.cache[texts[i]]
        self.cache_hits += n - len(miss_texts)
        self.cache_misses += len(miss_texts)
        return [r if r is not None else t for r, t in zip(results, texts)]


def translate_message_content(content: str, tr: Translator, stats: Dict[str, int]) -> Tuple[str, int]:
    """Translate one message content string; returns (new_text, n_jobs)."""
    if not content or _alpha_count(content) < MIN_ALPHA:
        return content, 0
    segs = segment_content(content)
    if not any(k == "N" and _alpha_count(c) >= MIN_ALPHA for k, c in segs):
        return content, 0
    jobs: List[Tuple[int, str]] = []      # (seg_index, text)
    for idx, (kind, chunk) in enumerate(segs):
        if kind == "N" and _alpha_count(chunk) >= MIN_ALPHA:
            jobs.append((idx, chunk))
    texts = [t for _, t in jobs]
    # pack jobs into token-budget batches (sorted by length for dense pads)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    translated: List[str] = [""] * len(texts)
    batch: List[int] = []
    budget = 0
    for i in order:
        t = texts[i]
        est = max(8, len(t) // 3) + 40
        if batch and budget + est > BATCH_TOKENS:
            res = tr.translate_batch([texts[j] for j in batch])
            for j, r in zip(batch, res):
                translated[j] = r
            batch, budget = [], 0
        batch.append(i)
        budget += est
    if batch:
        res = tr.translate_batch([texts[j] for j in batch])
        for j, r in zip(batch, res):
            translated[j] = r
    # reassemble
    out = []
    for k, (kind, chunk) in enumerate(segs):
        hit = next((n for n, (si, _) in enumerate(jobs) if si == k), None)
        out.append(translated[hit] if hit is not None else chunk)
    new_text = "".join(out)
    stats["segments"] += len(jobs)
    return new_text, len(jobs)


def derive_conversations(msgs, convs, new_msgs):
    """conversations mirrors messages 1:1; map translated content by index."""
    if convs is None:
        return None
    out = []
    for i, c in enumerate(convs):
        val = c.get("value")
        if i < len(new_msgs):
            frm = c.get("from")
            exp = ROLE_OUT.get(new_msgs[i].get("role"), new_msgs[i].get("role"))
            if frm == exp:
                val = new_msgs[i].get("content")
        out.append({"from": c.get("from"), "value": val})
    return out


class Progress:
    def __init__(self, path: Path):
        self.path = path
        self.data = {"shards": {}}
        if path.exists():
            self.data = json.loads(path.read_text())

    def get(self, rel: str, rows_total: int) -> Dict:
        return self.data["shards"].setdefault(
            rel, {"rows_total": rows_total, "rows_done": 0, "parts": 0, "final": False,
                  "uploaded_parts": []})

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        os.replace(tmp, self.path)


def main() -> None:
    global WORK, CHECKPOINT_ROWS, CHECKPOINT_SECS
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--limit-rows", type=int, default=0, help="rows per shard (benchmark)")
    ap.add_argument("--checkpoint-rows", type=int, default=CHECKPOINT_ROWS)
    ap.add_argument("--checkpoint-secs", type=int, default=CHECKPOINT_SECS)
    ap.add_argument("--only", default="", help="substring filter on shard path")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--bracket-workers", type=int, default=12,
                    help="processes for the spaCy/marker bracketing stage (0 = in-process)")
    ap.add_argument("--rest-frac", type=float, default=None,
                    help="sampling: translate all ghana_chat rows plus a stratified sample "
                         "of the other subsets totalling REST_FRAC * ghana_chat rows "
                         "(1.0 = balanced 50/50; omit to translate everything)")
    ap.add_argument("--max-new", type=int, default=MAX_NEW_TOKENS)
    args = ap.parse_args()
    WORK = Path(args.work)
    CHECKPOINT_ROWS, CHECKPOINT_SECS = args.checkpoint_rows, args.checkpoint_secs
    global _POOL_WORKERS
    _POOL_WORKERS = args.bracket_workers

    from huggingface_hub import HfApi, hf_hub_download

    src_dir = WORK / "src"
    out_dir = WORK / "out"
    final_dir = WORK / "final"
    for d in (src_dir, out_dir, final_dir):
        d.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    if not args.no_upload:
        api.create_repo(DST_REPO, repo_type="dataset", exist_ok=True)

    info = api.dataset_info(SRC_REPO, files_metadata=True)
    files = [s.rfilename for s in info.siblings
             if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet")
             and Path(s.rfilename).name.startswith("train-")]
    files.sort(key=lambda f: (not f.startswith("data/ghana_chat"), f))
    if args.only:
        files = [f for f in files if args.only in f]
    if args.limit_shards:
        files = files[: args.limit_shards]
    print(f"[plan] {len(files)} train shards", flush=True)

    progress = Progress(WORK / "progress.json")

    def count_parquet_rows(rel: str) -> int:
        local = src_dir / rel
        if not local.exists():
            hf_hub_download(repo_id=SRC_REPO, repo_type="dataset", filename=rel,
                            local_dir=str(src_dir))
            local = src_dir / rel
        return pq.ParquetFile(local).metadata.num_rows

    def build_plan(frac: float) -> Dict:
        """ghana_chat in full; the rest stratified to frac * ghana_chat rows."""
        if "plan" in progress.data and progress.data["plan"].get("_frac") == frac:
            return progress.data["plan"]
        counts = {}
        for rel in files:
            counts[rel] = count_parquet_rows(rel)
        ghana = [f for f in files if "/ghana_chat/" in f]
        rest = [f for f in files if "/ghana_chat/" not in f]
        ghana_total = sum(counts[f] for f in ghana)
        rest_total = sum(counts[f] for f in rest)
        rest_target = round(ghana_total * frac)
        plan: Dict = {"_frac": frac, "ghana_total": ghana_total,
                      "rest_target": rest_target, "shards": {}}
        for f in ghana:
            plan["shards"][f] = {"mode": "all", "rows_total": counts[f]}
        remaining = rest_target
        for i, f in enumerate(rest):
            if i == len(rest) - 1:
                n = remaining
            else:
                n = min(remaining, round(rest_target * counts[f] / max(1, rest_total)))
            n = max(0, min(n, counts[f], remaining))
            remaining -= n
            stride = max(1, round(counts[f] / n)) if n > 0 else 0
            plan["shards"][f] = {"mode": "sample" if n < counts[f] else "all",
                                 "target": n, "stride": stride,
                                 "rows_total": counts[f]}
        progress.data["plan"] = plan
        progress.save()
        print(f"[plan] ghana_total={ghana_total} rest_total={rest_total} "
              f"rest_target={rest_target} (frac={frac})", flush=True)
        return plan

    plan = build_plan(args.rest_frac) if args.rest_frac is not None else None
    OUT_SCHEMA = build_union_schema(files, src_dir, hf_hub_download)
    print(f"[schema] unified output schema: {len(OUT_SCHEMA.names)} columns, "
          f"{OUT_SCHEMA.field('messages').type}", flush=True)

    tr = Translator(max_new=args.max_new, engine=args.engine)
    stats = {"segments": 0, "rows": 0, "empty_out": 0}
    t_start = time.time()
    last_upload = time.time()

    def commit_ops(ops, message: str, attempts: int = 3) -> bool:
        """Create one batched commit (many files per commit = few commits/hour),
        retrying on HF rate limits; returns True iff the commit landed."""
        for attempt in range(attempts):
            try:
                api.create_commit(repo_id=DST_REPO, repo_type="dataset",
                                  operations=ops, commit_message=message)
                return True
            except Exception as e:
                msg = str(e).splitlines()[0][:160] if str(e) else type(e).__name__
                print(f"[upload] attempt {attempt + 1}/{attempts} failed: {msg}",
                      flush=True)
                if "EntryNotFound" in msg or "404" in msg:
                    return False          # missing file (e.g. parts already gone)
                if attempt < attempts - 1:
                    time.sleep(min(30 * (attempt + 1), 120))
        return False

    def upload_checkpoint(force: bool = False) -> None:
        nonlocal last_upload
        if args.no_upload:
            return
        if not force and time.time() - last_upload < CHECKPOINT_SECS:
            return
        try:
            from huggingface_hub import CommitOperationAdd

            pending: List[Tuple[str, int]] = []
            ops: List[object] = []
            for rel, st in progress.data["shards"].items():
                subset = Path(rel).parent.name
                for pi in range(st.get("parts", 0)):
                    if pi in st.get("uploaded_parts", []):
                        continue
                    p = out_dir / subset / f"{Path(rel).name}.part-{pi:05d}.parquet"
                    if not p.exists():
                        continue
                    ops.append(CommitOperationAdd(path_in_repo=f"_parts/{subset}/{p.name}",
                                                  path_or_fileobj=str(p)))
                    pending.append((rel, pi))
            ops.append(CommitOperationAdd(path_in_repo="progress.json",
                                          path_or_fileobj=str(progress.path)))
            ok = True
            for g0 in range(0, len(ops), 50):        # chunk big checkpoints
                if not commit_ops(ops[g0:g0 + 50],
                                  f"checkpoint {time.strftime('%H:%M')} rows={stats['rows']}"):
                    ok = False
                    break
            if ok:
                for rel, pi in pending:
                    st = progress.data["shards"][rel]
                    if pi not in st["uploaded_parts"]:
                        st["uploaded_parts"].append(pi)
                progress.save()
                rate = stats["rows"] / max(1e-9, time.time() - t_start)
                hit = tr.cache_hits / max(1, tr.cache_hits + tr.cache_misses)
                print(f"[ckpt] rows={stats['rows']} segs={stats['segments']} "
                      f"rate={rate:.1f} rows/s cache_hit={hit:.0%} "
                      f"repaired={tr.tags_repaired} pushed={len(pending)} "
                      f"elapsed={(time.time()-t_start)/60:.0f}min", flush=True)
            else:
                print("[upload] checkpoint incomplete; retrying next cycle", flush=True)
        except Exception as e:
            print(f"[upload] checkpoint failed ({type(e).__name__}); "
                  f"retrying next cycle", flush=True)
        finally:
            last_upload = time.time()

    def finalize_shard(rel: str, schema: pa.Schema) -> None:
        st = progress.get(rel, 0)
        subset = Path(rel).parent.name
        name = Path(rel).name
        tables = []
        for pi in range(st["parts"]):
            p = out_dir / subset / f"{name}.part-{pi:05d}.parquet"
            if not p.exists():
                if args.no_upload:
                    raise RuntimeError(f"missing part {p}")
                hf_hub_download(repo_id=DST_REPO, repo_type="dataset",
                                filename=f"_parts/{subset}/{p.name}",
                                local_dir=str(WORK / "parts_dl"))
                p = WORK / "parts_dl" / f"_parts/{subset}/{p.name}"
            tables.append(normalize_to_schema(pq.read_table(p), OUT_SCHEMA))
        tbl = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
        # crash-resume can re-translate a block; drop duplicate rows by id
        if "id" in tbl.column_names:
            ids = tbl.column("id").to_pylist()
            seen_ids: Set[str] = set()
            keep_idx = [i for i, x in enumerate(ids) if not (x in seen_ids or seen_ids.add(x))]
            if len(keep_idx) < tbl.num_rows:
                print(f"[final] {rel}: dropping {tbl.num_rows - len(keep_idx)} duplicate rows",
                      flush=True)
                tbl = tbl.take(keep_idx)
        tbl, restored = restore_inputs(tbl)
        if restored:
            print(f"[final] {rel}: restored {restored} input turns to English",
                  flush=True)
        dest = final_dir / subset / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, dest, row_group_size=256)
        if not args.no_upload:
            api.upload_file(path_or_fileobj=str(dest), path_in_repo=rel,
                            repo_id=DST_REPO, repo_type="dataset")
        if not args.no_upload:
            try:
                from huggingface_hub import CommitOperationAdd

                if not commit_ops([CommitOperationAdd(path_in_repo=rel,
                                                      path_or_fileobj=str(dest))],
                                  f"final {rel} ({tbl.num_rows} rows)"):
                    st["final"] = False          # retry consolidation on next resume
                    progress.save()
                    print(f"[final] upload of {rel} failed; will retry on resume", flush=True)
                    return
            except Exception as e:
                print(f"[final] upload failed ({type(e).__name__}); will retry on resume",
                      flush=True)
                st["final"] = False
                progress.save()
                return
        st["final"] = True
        progress.save()
        if not args.no_upload:
            try:
                from huggingface_hub import CommitOperationDelete

                del_ops = [CommitOperationDelete(
                    path_in_repo=f"_parts/{subset}/{name}.part-{pi:05d}.parquet")
                    for pi in range(st["parts"])]
                commit_ops(del_ops, f"cleanup parts for {rel}")
            except Exception as e:
                print(f"[final] part cleanup skipped ({type(e).__name__})", flush=True)
        print(f"[final] {rel}: {tbl.num_rows} rows", flush=True)

    for rel in files:
        st = progress.get(rel, 0)
        if st["final"]:
            continue
        local = hf_hub_download(repo_id=SRC_REPO, repo_type="dataset", filename=rel,
                                local_dir=str(src_dir))
        table = pq.read_table(local)
        st["rows_total"] = table.num_rows
        schema = table.schema

        def extend_schema(s: pa.Schema) -> pa.Schema:
            """Add <col>_en columns carrying the untranslated source text."""
            fields = list(s)
            if "messages" in s.names and "messages_en" not in s.names:
                fields.append(pa.field("messages_en", s.field("messages").type))
            if "conversations" in s.names and "conversations_en" not in s.names:
                fields.append(pa.field("conversations_en", s.field("conversations").type))
            return pa.schema(fields)

        out_schema = extend_schema(schema)
        need_cols = [n for n in ("id", "source", "subset", "messages")
                     if n in schema.names]
        rows_done = st["rows_done"]
        pinfo = (plan["shards"].get(rel) if plan else None) or {"mode": "all"}

        def keep_src(src_r: int) -> bool:
            if pinfo.get("mode") != "sample":
                return True
            stride = pinfo.get("stride", 1)
            return stride > 0 and (src_r % stride) == 0

        print(f"[shard] {rel}: {table.num_rows} rows, resuming at {rows_done}, "
              f"mode={pinfo.get('mode')} target={pinfo.get('target', 'all')}", flush=True)

        part_rows: List[dict] = []
        part_idx = st["parts"]
        subset = Path(rel).parent.name
        (out_dir / subset).mkdir(parents=True, exist_ok=True)

        def flush_part() -> None:
            nonlocal part_rows, part_idx
            if not part_rows:
                return
            tbl = pa.Table.from_pylist(part_rows, schema=OUT_SCHEMA)
            p = out_dir / subset / f"{Path(rel).name}.part-{part_idx:05d}.parquet"
            tmp = p.with_suffix(".tmp")
            pq.write_table(tbl, tmp, row_group_size=256)
            os.replace(tmp, p)
            st["parts"] = part_idx + 1
            st["rows_done"] = rows_done
            progress.save()
            print(f"[part] {p.name}: {tbl.num_rows} rows (done {st['rows_done']})", flush=True)
            part_rows = []
            part_idx += 1

        start_row = rows_done
        r = start_row
        while r < table.num_rows:
            if args.limit_rows and (r - start_row) >= args.limit_rows:
                break
            block_end = min(r + BLOCK_ROWS, table.num_rows)
            if args.limit_rows:
                block_end = min(block_end, start_row + args.limit_rows)
            rows = []
            for rr in range(r, block_end):
                if not keep_src(rr):
                    continue
                rows.append({k: table.column(k)[rr].as_py() for k in need_cols})
            # gather every natural-language segment in the block, translate
            # them in bulk (the cache dedups repeats), then reassemble
            seg_cache: Dict[Tuple[int, int], List[Tuple[str, str]]] = {}
            job_list: List[Tuple[int, int, int, str]] = []
            for ri, row in enumerate(rows):
                msgs = row.get("messages")
                if not msgs:
                    continue
                for mi, m in enumerate(msgs):
                    content = m.get("content")
                    if not (isinstance(content, str) and content):
                        continue
                    # inputs stay English: only assistant (output) turns are
                    # translated. system/user/tool contents and reasoning_content
                    # are copied through from the source untouched.
                    if m.get("role") != "assistant":
                        continue
                    if _alpha_count(content) < MIN_ALPHA:
                        continue
                    segs = segment_content(content)
                    if not any(kind == "N" and _alpha_count(x) >= MIN_ALPHA
                               for kind, x in segs):
                        continue
                    seg_cache[(ri, mi)] = segs
                    for si, (kind, chunk) in enumerate(segs):
                        if kind == "N" and _alpha_count(chunk) >= MIN_ALPHA:
                            job_list.append((ri, mi, si, chunk))
            if job_list:
                translated = tr.translate_batch([t for *_, t in job_list])
                for (ri, mi, si, _), new in zip(job_list, translated):
                    seg_cache[(ri, mi)][si] = ("N", new)
                stats["segments"] += len(job_list)
                print(f"[block] kept={len(rows)} jobs={len(job_list)} "
                      f"bracket={tr.t_bracket:.1f}s gen={tr.t_generate:.1f}s",
                      flush=True)
            for ri, row in enumerate(rows):
                msgs = row.get("messages")
                if msgs:
                    # keep the untranslated source alongside the translation
                    row["messages_en"] = msgs
                    new_msgs = []
                    for mi, m in enumerate(msgs):
                        content = m.get("content")
                        if (ri, mi) in seg_cache:
                            new_m = dict(m)
                            new_m["content"] = "".join(c for _, c in seg_cache[(ri, mi)])
                            new_msgs.append(new_m)
                        else:
                            new_msgs.append(dict(m))
                    row["messages"] = new_msgs
                part_rows.append({n: row.get(n) for n in OUT_SCHEMA.names})
                stats["rows"] += 1
                if len(part_rows) >= CHECKPOINT_ROWS:
                    flush_part()
                    upload_checkpoint()
            rows_done = block_end
            r = block_end
        flush_part()
        finalize_shard(rel, schema)
        upload_checkpoint(force=True)
        del table

    hit = tr.cache_hits / max(1, tr.cache_hits + tr.cache_misses)
    print(f"[stats] rows={stats['rows']} segs={stats['segments']} "
          f"unique_translated={tr.cache_misses} cache_hit={hit:.0%} "
          f"tags_repaired={tr.tags_repaired} elapsed={(time.time()-t_start)/60:.1f}min",
          flush=True)
    upload_checkpoint(force=True)
    print("[done] all shards", flush=True)


if __name__ == "__main__":
    main()
