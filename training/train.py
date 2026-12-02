"""
train.py — High-Throughput Bidirectional SFT for Gemma-3-1B across 693 African Languages.

Target: 5 Full Epochs with Early Stopping after 1 epoch without BLEU/chrF improvement.
Optimized for NVIDIA H200 (Hopper, 140GB VRAM, bfloat16 + TF32).
"""

import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import sacrebleu
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Enable Hopper TF32
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class BufferedAfricanDataset:
    """Rotating in-memory buffer across 693 language Parquet shards."""

    def __init__(self, shard_files: List[str], pool_size: int = 60, samples_per_shard: int = 400):
        self.shard_files = shard_files
        self.pool_size = min(pool_size, len(shard_files))
        self.samples_per_shard = samples_per_shard
        self.buffer: List[Tuple[str, str, str]] = []
        self._refill()

    def _refill(self):
        picked = random.sample(self.shard_files, self.pool_size)
        new_items = []
        for sf in picked:
            try:
                t = pq.read_table(sf, columns=["instruction", "response", "lang"])
                n = len(t)
                k = min(self.samples_per_shard, n)
                indices = random.sample(range(n), k)
                insts = t["instruction"]
                resps = t["response"]
                langs = t["lang"]
                for idx in indices:
                    new_items.append((insts[idx].as_py(), resps[idx].as_py(), langs[idx].as_py()))
            except Exception as e:
                print(f"Warning: could not read {sf}: {e}")
        random.shuffle(new_items)
        self.buffer = new_items

    def get_batch(self, batch_size: int = 32) -> List[Tuple[str, str, str]]:
        if len(self.buffer) < batch_size:
            self._refill()
        batch = self.buffer[:batch_size]
        self.buffer = self.buffer[batch_size:]
        return batch


class ProportionalDataset:
    """Sequential streams per config/direction, sampled in exact dataset proportions."""

    def __init__(self, shard_files: List[str], seed: int = 42):
        self.rng = random.Random(seed)
        self.rows: List[Tuple[str, str, str]] = []
        self.groups = defaultdict(list)
        for sf in shard_files:
            config = os.path.basename(os.path.dirname(sf))
            t = pq.read_table(sf, columns=["instruction", "response", "lang", "direction"])
            insts = t["instruction"].to_pylist()
            resps = t["response"].to_pylist()
            langs = t["lang"].to_pylist()
            dirs = t["direction"].to_pylist()
            for inst, resp, lang, direction in zip(insts, resps, langs, dirs):
                group = (config, direction or "")
                self.groups[group].append(len(self.rows))
                self.rows.append((inst, resp, lang))
        self.total = len(self.rows)
        if self.total == 0:
            raise RuntimeError("No training rows found")
        self.group_names = sorted(self.groups)
        self.carry = {g: 0.0 for g in self.group_names}
        print(f"Proportional sampler groups: {len(self.group_names)}")
        for group in sorted(self.group_names, key=lambda g: len(self.groups[g]), reverse=True)[:15]:
            print(f"  {group[0]}/{group[1]}: {len(self.groups[group]):,} rows ({len(self.groups[group]) / self.total:.2%})")
        self._reshuffle()

    def _reshuffle(self):
        self.streams = {}
        self.cursor = {}
        for group, indices in self.groups.items():
            order = list(indices)
            self.rng.shuffle(order)
            self.streams[group] = order
            self.cursor[group] = 0

    def _take(self, group, count: int) -> List[Tuple[str, str, str]]:
        order = self.streams[group]
        start = self.cursor[group]
        end = min(start + count, len(order))
        chosen = order[start:end]
        self.cursor[group] = end
        return [self.rows[i] for i in chosen]

    def state_dict(self):
        return {
            "carry": dict(self.carry),
            "cursor": dict(self.cursor),
            "streams": {g: list(order) for g, order in self.streams.items()},
            "rng": self.rng.getstate(),
        }

    def load_state_dict(self, state):
        expected = set(self.streams)
        saved = set(s if isinstance(s, tuple) else tuple(s) for s in state["streams"])
        if saved != expected:
            print(
                ">> Sampler state skipped: dataset groups changed "
                f"(saved {len(saved)} groups vs current {len(expected)} groups). Restarting proportional streams."
            )
            self._reshuffle()
            return False
        self.carry = dict(state["carry"])
        self.cursor = dict(state["cursor"])
        self.streams = {g: list(order) for g, order in state["streams"].items()}
        self.rng.setstate(state["rng"])
        return True

    def get_batch(self, batch_size: int = 32) -> List[Tuple[str, str, str]]:
        for group in self.group_names:
            self.carry[group] += batch_size * len(self.groups[group]) / self.total
        quotas = {group: int(self.carry[group]) for group in self.group_names}
        for group in self.group_names:
            self.carry[group] -= quotas[group]
        allocated = sum(quotas.values())
        for group in self.group_names:
            cap = len(self.streams[group]) - self.cursor[group]
            if quotas[group] > cap:
                allocated -= quotas[group] - cap
                self.carry[group] += quotas[group] - cap
                quotas[group] = cap
        if allocated < batch_size:
            candidates = sorted(
                [g for g in self.group_names if quotas[g] < len(self.streams[g]) - self.cursor[g]],
                key=lambda g: (self.carry[g], len(self.groups[g])),
                reverse=True,
            )
            while allocated < batch_size and candidates:
                group = candidates[0]
                if quotas[group] >= len(self.streams[group]) - self.cursor[group]:
                    candidates.pop(0)
                    continue
                quotas[group] += 1
                allocated += 1
                self.carry[group] = max(0.0, self.carry[group] - 1.0)
        if allocated > batch_size:
            candidates = sorted(
                [g for g in self.group_names if quotas[g] > 0],
                key=lambda g: self.carry[g],
            )
            while allocated > batch_size and candidates:
                group = candidates[0]
                if quotas[group] <= 0:
                    candidates.pop(0)
                    continue
                quotas[group] -= 1
                allocated -= 1
                self.carry[group] += 1.0
        batch = []
        for group in self.group_names:
            if quotas[group] > 0:
                batch.extend(self._take(group, quotas[group]))
        self.rng.shuffle(batch)
        if all(self.cursor[g] >= len(self.streams[g]) for g in self.group_names):
            self._reshuffle()
        return batch


def collate_and_mask(
    batch: List[Tuple[str, str, str]],
    tok: AutoTokenizer,
    max_seq_len: int = 1024,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepares input_ids, attention_mask, and labels (prompt tokens masked with -100)."""
    all_input_ids, all_masks, all_labels = [], [], []

    for inst, resp, _ in batch:
        p_str = f"<bos><start_of_turn>user\n{inst}<end_of_turn>\n<start_of_turn>model\n"
        f_str = f"<bos><start_of_turn>user\n{inst}<end_of_turn>\n<start_of_turn>model\n{resp}<end_of_turn>"

        p_ids = tok.encode(p_str, add_special_tokens=False)
        f_ids = tok.encode(f_str, add_special_tokens=False)[:max_seq_len]

        p_len = min(len(p_ids), len(f_ids))
        lbls = [-100] * p_len + f_ids[p_len:]
        mask = [1] * len(f_ids)

        all_input_ids.append(f_ids)
        all_masks.append(mask)
        all_labels.append(lbls)

    max_len = max(len(x) for x in all_input_ids)
    padded_inputs = [x + [tok.pad_token_id] * (max_len - len(x)) for x in all_input_ids]
    padded_masks = [x + [0] * (max_len - len(x)) for x in all_masks]
    padded_labels = [x + [-100] * (max_len - len(x)) for x in all_labels]

    return (
        torch.tensor(padded_inputs, dtype=torch.long, device=device),
        torch.tensor(padded_masks, dtype=torch.long, device=device),
        torch.tensor(padded_labels, dtype=torch.long, device=device),
    )


def build_nsanku_metric_rows(path: str, corpus: str = "nsanku") -> List[Tuple[str, str, str, str, str]]:
    """Load nsanku-mt-benchmark paragraph pairs (all sources combined) as metric rows."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append((item["instruction"], item["response"], item.get("lang", ""), item.get("direction", ""), corpus))
    return rows


def build_metric_set(val_files: List[str], max_samples: int = 96, seed: int = 42, corpus: str = "trainval") -> List[Tuple[str, str, str, str, str]]:
    rng = random.Random(seed)
    per_file = max(1, max_samples // max(1, len(val_files)))
    rows = []
    for sf in val_files:
        try:
            t = pq.read_table(sf, columns=["instruction", "response", "lang", "direction"])
            n = len(t)
            if n == 0:
                continue
            k = min(per_file, n)
            indices = rng.sample(range(n), k)
            insts = t["instruction"]
            resps = t["response"]
            langs = t["lang"]
            dirs = t["direction"]
            for idx in indices:
                rows.append((insts[idx].as_py(), resps[idx].as_py(), langs[idx].as_py(), dirs[idx].as_py(), corpus))
        except Exception as e:
            print(f"Warning: could not build metric rows from {sf}: {e}")
    rng.shuffle(rows)
    return rows[:max_samples]


def build_fixed_val_loss_rows(val_files: List[str], max_samples: int = 2048, seed: int = 1337) -> List[Tuple[str, str, str]]:
    """Deterministic, fixed val subset so val loss is comparable across evals."""
    rng = random.Random(seed)
    rows = []
    per_file = max(1, max_samples // max(1, len(val_files)))
    for sf in val_files:
        try:
            t = pq.read_table(sf, columns=["instruction", "response", "lang"])
            n = len(t)
            if n == 0:
                continue
            k = min(per_file, n)
            indices = rng.sample(range(n), k)
            insts = t["instruction"]
            resps = t["response"]
            langs = t["lang"]
            for idx in indices:
                rows.append((insts[idx].as_py(), resps[idx].as_py(), langs[idx].as_py()))
        except Exception as e:
            print(f"Warning: could not build val-loss rows from {sf}: {e}")
    rng.shuffle(rows)
    return rows[:max_samples]


def translate_for_metrics(model, tok, rows: List[Tuple], max_new_tokens=128, batch_size=16, device="cuda:0") -> List[str]:
    prompts = [f"<bos><start_of_turn>user\n{inst}<end_of_turn>\n<start_of_turn>model\n" for inst, *_ in rows]
    hypotheses = []
    old_padding_side = tok.padding_side
    tok.padding_side = "left"
    model.eval()
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tok(chunk, add_special_tokens=False, return_tensors="pt", padding=True).to(device)
            gen = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.convert_tokens_to_ids("<end_of_turn>"),
            )
            for i, seq in enumerate(gen):
                raw = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                hypotheses.append(raw)
    tok.padding_side = old_padding_side
    model.train()
    return hypotheses


def eval_translation_metrics(hypotheses: List[str], rows: List[Tuple]) -> Dict:
    references = [r[1] for r in rows]
    bleu = sacrebleu.corpus_bleu(hypotheses, [references], tokenize="intl").score
    chrf = sacrebleu.corpus_chrf(hypotheses, [references]).score

    # (corpus, direction) cells: each cell scored globally over all of its rows.
    cell_groups = defaultdict(lambda: {"refs": [], "hyps": []})
    for hyp, row in zip(hypotheses, rows):
        resp = row[1]
        direction = row[3]
        corpus = row[4] if len(row) > 4 else "default"
        if not (direction.startswith("en2") or direction.endswith("2en")):
            continue
        key = (corpus, direction)
        cell_groups[key]["refs"].append(resp)
        cell_groups[key]["hyps"].append(hyp)

    cells = {}
    for (corpus, direction), vals in sorted(cell_groups.items()):
        if len(vals["refs"]) < 4:
            continue
        c_bleu = sacrebleu.corpus_bleu(vals["hyps"], [vals["refs"]], tokenize="intl").score
        c_chrf = sacrebleu.corpus_chrf(vals["hyps"], [vals["refs"]]).score
        cells[f"{corpus}/{direction}"] = {
            "corpus": corpus,
            "direction": direction,
            "n": len(vals["refs"]),
            "bleu": round(c_bleu, 2),
            "chrf": round(c_chrf, 2),
            "score": round(c_chrf, 3),
        }

    # per corpus = mean of its direction cells; overall = mean of corpus scores
    # Average across corpora, per direction: one score for en2twi, another for twi2en.
    dir_cells = defaultdict(list)
    for name, vals in cells.items():
        dir_cells[name.split("/", 1)[1]].append(vals)
    per_direction_scores = {}
    dir_scores = []
    for direction, vals in sorted(dir_cells.items()):
        d_score = sum(v["score"] for v in vals) / len(vals)
        dir_scores.append(d_score)
        per_direction_scores[direction] = {
            "score": round(d_score, 3),
            "corpora": len(vals),
            "n": sum(v["n"] for v in vals),
            "by_corpus": {v["corpus"]: v["score"] for v in vals},
        }

    per_corpus = {}
    corpus_cells = defaultdict(list)
    for name, vals in cells.items():
        corpus_cells[name.split("/", 1)[0]].append(vals)
    for name, vals in sorted(corpus_cells.items()):
        per_corpus[name] = {"score": round(sum(v["score"] for v in vals) / len(vals), 3), "directions": len(vals)}

    # driver score for early stopping: mean of the two direction scores (reported separately, not merged)
    driver_score = sum(dir_scores) / len(dir_scores) if dir_scores else 0.0
    return {
        "bleu": round(bleu, 2),
        "chrf": round(chrf, 2),
        "score": round(driver_score, 3),
        "cells": cells,
        "per_direction": {k: v for k, v in cells.items()},
        "per_direction_scores": per_direction_scores,
        "per_corpus": per_corpus,
    }


def evaluate(model, tok, max_seq_len=1024, device="cuda:0", metric_rows=None, metric_max_new_tokens=128,
             metric_batch_size=8, batch_size=8, val_loss_rows=None, val_loss_batch_size=16):
    """Evaluate on a FIXED val subset (deterministic across evals) plus optional translation metrics."""
    model.eval()
    total_loss = 0.0
    n_loss_batches = 0
    if val_loss_rows:
        with torch.no_grad():
            for start in range(0, len(val_loss_rows), val_loss_batch_size):
                batch = val_loss_rows[start:start + val_loss_batch_size]
                input_ids, attention_mask, labels = collate_and_mask(batch, tok, max_seq_len, device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = nn.functional.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
                total_loss += loss.item()
                n_loss_batches += 1
    metrics = {"bleu": 0.0, "chrf": 0.0, "score": 0.0, "per_direction": {}}
    if metric_rows:
        hypotheses = translate_for_metrics(model, tok, metric_rows, metric_max_new_tokens, metric_batch_size, device)
        metrics = eval_translation_metrics(hypotheses, metric_rows)
    model.train()
    val_loss = total_loss / n_loss_batches if n_loss_batches else float("inf")
    return {"val_loss": val_loss, "val_loss_examples": len(val_loss_rows) if val_loss_rows else 0, **metrics}


def sample_generate(model, tok, samples: List[Tuple[str, str]], max_new_tokens=64, device="cuda:0"):
    model.eval()
    print("\n--- Live Translation Inspection ---")
    with torch.no_grad():
        for inst, expected in samples:
            prompt = f"<bos><start_of_turn>user\n{inst}<end_of_turn>\n<start_of_turn>model\n"
            enc = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)
            gen = model.generate(
                enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.convert_tokens_to_ids("<end_of_turn>"),
            )
            raw = tok.decode(gen[0, enc.shape[1]:], skip_special_tokens=True).strip()
            print(f"P: {inst[:65]}...")
            print(f"O: {raw[:70]}")
            print(f"R: {expected[:70]}\n")
    print("-----------------------------------\n")
    model.train()


def check_disk_space(path: str, min_free_gb: float = 20.0):
    free_gb = shutil.disk_usage(path).free / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(f"Disk space low: {free_gb:.1f} GB free < {min_free_gb} GB threshold.")




def push_to_hf_async(ckpt_dir: str, repo_id: str, commit_msg: str):
    import threading
    def _upload():
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
            api.upload_folder(
                folder_path=ckpt_dir,
                repo_id=repo_id,
                repo_type="model",
                commit_message=commit_msg,
                ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state.pt", "sampler.pt"],
            )
            print(f">> Successfully pushed checkpoint to Hugging Face ({repo_id}): {commit_msg}")
        except Exception as e:
            print(f"Warning: HF push failed: {e}")
    threading.Thread(target=_upload, daemon=True).start()

def prune_checkpoints(pattern: str, max_keep: int = 5, key_fn=None):
    dirs = glob.glob(pattern)
    if len(dirs) > max_keep:
        if key_fn is None:
            def default_key(p):
                m = re.findall(r"\d+", os.path.basename(p))
                return int(m[-1]) if m else os.path.getmtime(p)
            key_fn = default_key
        sorted_dirs = sorted(dirs, key=key_fn)
        to_remove = sorted_dirs[:-max_keep]
        for d in to_remove:
            try:
                shutil.rmtree(d)
                print(f">> Pruned older checkpoint: {d}")
            except Exception as e:
                print(f"Warning: could not prune {d}: {e}")

def find_latest_checkpoint(output_dir: str):
    dirs = glob.glob(os.path.join(output_dir, "step_*"))
    if not dirs:
        return None
    def step_num(path):
        m = re.search(r"step_(\d+)$", os.path.basename(path))
        return int(m.group(1)) if m else -1
    return max(dirs, key=step_num)


def save_training_state(ckpt_dir, model, tok, opt, scheduler, train_ds, eval_info):
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tok.save_pretrained(ckpt_dir)
    torch.save(opt.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
    torch.save(scheduler.state_dict(), os.path.join(ckpt_dir, "scheduler.pt"))
    torch.save({
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }, os.path.join(ckpt_dir, "rng_state.pt"))
    torch.save(train_ds.state_dict(), os.path.join(ckpt_dir, "sampler.pt"))
    with open(os.path.join(ckpt_dir, "eval_info.json"), "w") as f:
        json.dump(eval_info, f, indent=2)


def load_training_state(ckpt_dir, opt, scheduler, train_ds):
    loaded = []
    opt_path = os.path.join(ckpt_dir, "optimizer.pt")
    if os.path.exists(opt_path):
        opt.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=False))
        loaded.append("optimizer")
    scheduler_path = os.path.join(ckpt_dir, "scheduler.pt")
    scheduler_loaded = os.path.exists(scheduler_path)
    if scheduler_loaded:
        scheduler.load_state_dict(torch.load(scheduler_path, map_location="cpu", weights_only=False))
        loaded.append("scheduler")
    rng_path = os.path.join(ckpt_dir, "rng_state.pt")
    if os.path.exists(rng_path):
        state = torch.load(rng_path, map_location="cpu", weights_only=False)
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        if state.get("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
        loaded.append("rng")
    sampler_path = os.path.join(ckpt_dir, "sampler.pt")
    if os.path.exists(sampler_path):
        sampler_ok = train_ds.load_state_dict(torch.load(sampler_path, map_location="cpu", weights_only=False))
        if sampler_ok:
            loaded.append("sampler")
    print(f">> Loaded training state: {', '.join(loaded) if loaded else 'none'}")
    return scheduler_loaded


def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.05):
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="AfriSpeech/gemma-3-1b-translate-sft-best")
    parser.add_argument("--tokenizer", default="/mnt/volume_d2wey28/projects/nkrane-africa-gemma/tokenizer")
    parser.add_argument("--train-dir", default="/mnt/volume_d2wey28/projects/nkrane-ghana-gemma/data/train")
    parser.add_argument("--val-dir", default="/mnt/volume_d2wey28/projects/nkrane-ghana-gemma/data/val")
    parser.add_argument("--output-dir", default="/mnt/volume_d2wey28/projects/nkrane-ghana-gemma/checkpoints")
    parser.add_argument("--hf-repo", default="", help="HF repo id to push checkpoints")
    parser.add_argument("--resume", default=None, help="Resume training from checkpoint")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--epochs", type=float, default=5.0, help="Target number of full epochs")
    parser.add_argument("--epoch-examples", type=int, default=32000000, help="Number of examples per epoch")
    parser.add_argument("--patience-ratio", type=float, default=1.0, help="Early stopping patience as fraction of epoch")
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--eval-micro-batch", type=int, default=8)
    parser.add_argument("--metric-samples", type=int, default=96)
    parser.add_argument("--nsanku-eval", default="/mnt/volume_d2wey28/projects/nkrane-ghana-gemma/benchmarks/nsanku_eval.jsonl")
    parser.add_argument("--archives2data-eval", default="/mnt/volume_d2wey28/projects/nkrane-ghana-gemma/benchmarks/archives2data_eval.jsonl")
    parser.add_argument("--reset-best", action="store_true", help="Zero best-score bookkeeping after a metric definition change")
    parser.add_argument("--val-loss-samples", type=int, default=2048)
    parser.add_argument("--metric-batch-size", type=int, default=8)
    parser.add_argument("--metric-max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    effective_batch = args.batch_size * args.grad_accum
    steps_per_epoch = int(args.epoch_examples / effective_batch)
    max_steps = int(args.epochs * steps_per_epoch)
    patience_steps = int(args.patience_ratio * steps_per_epoch)

    print(f"Loading expanded tokenizer from: {args.tokenizer}")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Check for resume checkpoint
    resume_dir = None
    if args.resume == "latest":
        resume_dir = find_latest_checkpoint(args.output_dir)
        if resume_dir:
            print(f">> Latest checkpoint: {resume_dir}")
    elif args.resume and os.path.exists(args.resume):
        resume_dir = args.resume
    load_path = resume_dir or args.base_model
    start_step = 0
    best_val_loss = float("inf")
    best_val_loss_stop = float("inf")
    best_metric_score = float("-inf")
    steps_without_improvement = 0
    steps_without_loss_improvement = 0

    if resume_dir:
        print(f">> Resuming from checkpoint: {resume_dir}")
        eval_info_path = os.path.join(resume_dir, "eval_info.json")
        if os.path.exists(eval_info_path):
            with open(eval_info_path, "r") as f:
                info = json.load(f)
                start_step = info.get("step", 0)
                best_val_loss = info.get("best_val_loss", float("inf"))
                best_metric_score = info.get("best_metric_score", info.get("score", float("-inf")))
                steps_without_improvement = info.get("steps_without_improvement", 0)
                best_val_loss_stop = info.get("best_val_loss_stop", info.get("best_val_loss", float("inf")))
                steps_without_loss_improvement = info.get("steps_without_loss_improvement", 0)
                print(f"Loaded resume state: step={start_step}, best_val_loss={best_val_loss:.4f}, best_metric_score={best_metric_score:.3f}, stagnant={steps_without_improvement}")
        if args.reset_best:
            best_val_loss = float("inf")
            best_val_loss_stop = float("inf")
            best_metric_score = float("-inf")
            steps_without_improvement = 0
            steps_without_loss_improvement = 0
            print(">> Reset best-score bookkeeping (metric definition changed)")

    print(f"Loading model weights from: {load_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        load_path,
        dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="sdpa",
    )
    orig_vocab = model.get_input_embeddings().weight.shape[0]
    if orig_vocab != len(tok):
        print(f"Resizing embeddings from {orig_vocab} to {len(tok)}...")
        model.resize_token_embeddings(len(tok))

    model.train()

    train_files = sorted(glob.glob(os.path.join(args.train_dir, "**", "*.parquet"), recursive=True))
    val_files = sorted(glob.glob(os.path.join(args.val_dir, "**", "*.parquet"), recursive=True))
    print(f"Found {len(train_files)} train shards and {len(val_files)} val shards.")

    train_ds = ProportionalDataset(train_files, seed=42)
    # val-loss / translation metric use only the translation val split, so SFT chat data
    # does not shift the early-stopping signal.
    trans_val_files = [f for f in val_files if "sft_en" not in f]
    metric_rows = []
    nsanku_rows = build_nsanku_metric_rows(args.nsanku_eval) if args.nsanku_eval and os.path.exists(args.nsanku_eval) else []
    trainval_rows = build_metric_set(trans_val_files, max_samples=args.metric_samples, seed=42, corpus="trainval")
    # Keep English-pivot directions for every trained language (en2<L> and <L>2en), drop zh-pivot.
    trainval_rows = [r for r in trainval_rows if str(r[3]).startswith("en2") or str(r[3]).endswith("2en")]
    metric_rows = nsanku_rows + trainval_rows
    print(f"Eval corpora (translation metric): nsanku={len(nsanku_rows)} trainval={len(trainval_rows)} total={len(metric_rows)} | per-direction score = mean across corpora, no cross-direction averaging")

    val_loss_rows = build_fixed_val_loss_rows(trans_val_files, max_samples=args.val_loss_samples, seed=1337)
    print(f"Fixed val-loss set: {len(val_loss_rows)} examples (seed 1337, constant across all evals)")

    # Fixed sample checks for Twi
    test_samples = [
        ("Translate the text to Twi:  God so loved the world that he gave his only Son.", "Na Onyankopɔn dɔɔ wiase arama ma ɔmaa ne Ba a ɔwoo no koro no."),
        ("Translate the text to Twi:  Jesus went to <Accra> with Peter.", "Yesu kɔɔ <Accra> ne Peter."),
        ("Translate the text to English:  Mfitiaseɛ no Onyankopɔn bɔɔ ɔsoro ne asase.", "In the beginning God created the heavens and the earth."),
        ("Translate the text to Chinese:  Mfitiaseɛ no Onyankopɔn bɔɔ ɔsoro ne asase.", "起初，神创造天地。"),
    ]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(opt, args.warmup_steps, max_steps)

    scheduler_loaded = False
    if resume_dir:
        scheduler_loaded = load_training_state(resume_dir, opt, scheduler, train_ds)

    # Fast forward scheduler to current step if checkpoint had no scheduler state
    if start_step > 0 and not scheduler_loaded:
        for _ in range(start_step):
            scheduler.step()

    print("\n==========================================")
    print(f"Training started on {device} ({torch.cuda.get_device_name(0)})")
    print(f"Target Epochs: {args.epochs:.1f} ({max_steps:,} total steps)")
    print(f"Steps per Epoch: {steps_per_epoch:,} (Effective Batch Size: {effective_batch})")
    print(f"Early Stopping Patience: {patience_steps:,} steps ({args.patience_ratio:.2f} epoch)")
    print(f"Resuming from Step: {start_step:,} | Best Val Loss: {best_val_loss_stop:.4f} | Best chrF Score: {best_metric_score:.3f}")
    print(f"Evaluation every: {args.eval_every} steps | Save every: {args.save_every} steps")
    print(f"Metrics: sacreBLEU + chrF on {len(metric_rows)} examples | en2twi and twi2en scored separately (mean across corpora each)")
    print("==========================================\n")

    step = start_step
    accum_loss = 0.0
    t_step = time.time()
    tokens_processed = 0

    opt.zero_grad()

    while step < max_steps:
        # Micro-batches for gradient accumulation
        for _ in range(args.grad_accum):
            batch = train_ds.get_batch(args.batch_size)
            input_ids, attention_mask, labels = collate_and_mask(batch, tok, args.max_seq_len, device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            ce_loss = nn.functional.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            loss = ce_loss / args.grad_accum
            loss.backward()

            accum_loss += loss.item() * args.grad_accum
            tokens_processed += (labels != -100).sum().item()

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        opt.zero_grad()
        step += 1

        # Logging
        if step % 50 == 0 or step == start_step + 1:
            dt = time.time() - t_step
            tok_s = tokens_processed / max(dt, 0.001)
            lr_cur = scheduler.get_last_lr()[0]
            current_epoch = step / steps_per_epoch
            print(
                f"Step {step:7d}/{max_steps} (Epoch {current_epoch:.2f}/{args.epochs:.1f}) | "
                f"Loss: {accum_loss / 50 if step > start_step + 1 else accum_loss:.4f} | "
                f"LR: {lr_cur:.2e} | "
                f"Speed: {tok_s:5.0f} tok/s | "
                f"VRAM: {torch.cuda.max_memory_allocated(device)/1e9:.1f}GB"
            )
            accum_loss = 0.0
            tokens_processed = 0
            t_step = time.time()

        # Disk space check
        if step % 200 == 0:
            check_disk_space(args.output_dir, min_free_gb=15.0)

        # Evaluation & live sample inspection
        if step % args.eval_every == 0:
            result = evaluate(
                model,
                tok,
                args.max_seq_len,
                device=device,
                metric_rows=metric_rows,
                metric_max_new_tokens=args.metric_max_new_tokens,
                metric_batch_size=args.metric_batch_size,
                batch_size=args.eval_micro_batch,
                val_loss_rows=val_loss_rows,
            )
            val_loss = result["val_loss"]
            bleu = result["bleu"]
            chrf = result["chrf"]
            score = result["score"]
            current_epoch = step / steps_per_epoch
            print(f"\n[Evaluation @ Step {step} (Epoch {current_epoch:.2f})]")
            print(f"Validation Loss: {val_loss:.4f} (Best: {best_val_loss:.4f})")
            print(f"sacreBLEU: {bleu:.2f} | chrF: {chrf:.2f} | Score: {score:.3f} (Best: {best_metric_score:.3f})")
            per_direction = result["per_direction"]
            per_corpus = result.get("per_corpus", {})
            dir_scores = result.get("per_direction_scores", {})

            cells = result.get("cells", {})
            # Persist a durable trend record so reporting survives restarts and metric changes.
            try:
                trend_rec = {
                    "step": step,
                    "epoch": round(current_epoch, 3),
                    "val_loss": round(val_loss, 4),
                    "bleu": round(bleu, 2),
                    "chrf": round(chrf, 2),
                    "en2twi_chrf": cells.get("nsanku/en2twi", {}).get("chrf"),
                    "twi2en_chrf": cells.get("nsanku/twi2en", {}).get("chrf"),
                    "en2twi_bleu": cells.get("nsanku/en2twi", {}).get("bleu"),
                    "twi2en_bleu": cells.get("nsanku/twi2en", {}).get("bleu"),
                    "trainval_en2twi_chrf": cells.get("trainval/en2twi", {}).get("chrf"),
                    "trainval_twi2en_chrf": cells.get("trainval/twi2en", {}).get("chrf"),
                    "en2twi_score": (dir_scores.get("en2twi") or {}).get("score"),
                    "twi2en_score": (dir_scores.get("twi2en") or {}).get("score"),
                    "corpora": sorted(set(v["corpus"] for v in cells.values())) if cells else [],
                }
                with open(os.path.join(args.output_dir, "eval_trend.jsonl"), "a", encoding="utf-8") as tf:
                    tf.write(json.dumps(trend_rec) + "\n")
            except Exception as _te:
                print(f"Warning: could not write trend record: {_te}")
            for cell_name, v in sorted(cells.items()):
                print(f"  {cell_name}: n={v['n']} chrf={v['chrf']:.1f} bleu={v['bleu']:.1f} score={v['score']:.3f}")
            for direction, v in sorted(dir_scores.items()):
                breakdown = ", ".join(f"{c}:{s:.2f}" for c, s in sorted(v["by_corpus"].items()))
                print(f"DIRECTION SCORE {direction}: {v['score']:.3f}  (mean of corpora -> {breakdown})")
            sample_generate(model, tok, test_samples, max_new_tokens=64, device=device)

            # Dual early stopping: chrF score AND val loss must BOTH be stagnant.
            chrf_improved = score > best_metric_score
            loss_improved = val_loss < best_val_loss_stop

            if chrf_improved:
                steps_without_improvement = 0
            else:
                steps_without_improvement += args.eval_every

            if loss_improved:
                best_val_loss_stop = val_loss
                steps_without_loss_improvement = 0
            else:
                steps_without_loss_improvement += args.eval_every

            print(f"-- chrF stagnant: {steps_without_improvement:,}/{patience_steps:,} steps | val-loss stagnant: {steps_without_loss_improvement:,}/{patience_steps:,} steps")

            if chrf_improved:
                best_val_loss = min(best_val_loss, val_loss)
                best_metric_score = score
                best_dir = os.path.join(args.output_dir, "best")
                print(f">> chrF improvement (+{score - best_metric_score:.3f})! Saving best checkpoint (chrF: {chrf:.2f}, BLEU: {bleu:.2f}) to {best_dir}...")
                eval_info = {
                    "step": step,
                    "epoch": current_epoch,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                    "best_val_loss_stop": best_val_loss_stop,
                    "bleu": bleu,
                    "chrf": chrf,
                    "score": score,
                    "best_metric_score": best_metric_score,
                    "steps_without_improvement": steps_without_improvement,
                    "steps_without_loss_improvement": steps_without_loss_improvement,
                    "per_direction": per_direction,
                    "per_corpus": per_corpus,
                    "cells": cells,
                    "per_direction_scores": dir_scores,
                }
                save_training_state(best_dir, model, tok, opt, scheduler, train_ds, eval_info)

                v_best_dir = os.path.join(args.output_dir, f"best_step_{step}")
                save_training_state(v_best_dir, model, tok, opt, scheduler, train_ds, eval_info)

                prune_checkpoints(os.path.join(args.output_dir, "best_step_*"), max_keep=5)

                if args.hf_repo:
                    push_to_hf_async(best_dir, args.hf_repo, f"New Best Checkpoint @ Step {step} (chrF: {chrf:.2f})")

            if steps_without_improvement >= patience_steps and steps_without_loss_improvement >= patience_steps:
                print(f"\n==========================================")
                print(f"EARLY STOPPING TRIGGERED @ Step {step} (Epoch {current_epoch:.2f})!")
                print(f"chrF stagnant for {steps_without_improvement:,} steps AND val-loss stagnant for {steps_without_loss_improvement:,} steps (threshold {patience_steps:,}).")
                print(f"Best chrF Score: {best_metric_score:.3f}")
                print(f"Best Validation Loss: {best_val_loss_stop:.4f}")
                print(f"==========================================\n")
                break

        # Periodic latest checkpoint (Keep last 5 latest checkpoints)
        if step % args.save_every == 0:
            ckpt_dir = os.path.join(args.output_dir, f"step_{step}")
            print(f">> Saving periodic checkpoint to {ckpt_dir}...")
            save_training_state(ckpt_dir, model, tok, opt, scheduler, train_ds, {
                "step": step,
                "epoch": current_epoch,
                "val_loss": val_loss if "val_loss" in locals() else None,
                "best_val_loss": best_val_loss,
                "bleu": bleu if "bleu" in locals() else None,
                "chrf": chrf if "chrf" in locals() else None,
                "score": score if "score" in locals() else None,
                "best_metric_score": best_metric_score,
                "steps_without_improvement": steps_without_improvement,
            })
            
            # Keep strictly the last 5 latest step checkpoints
            prune_checkpoints(os.path.join(args.output_dir, "step_*"), max_keep=5)

    print(f"\nTraining completed! Final step reached: {step}/{max_steps}")
    final_dir = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    print(f"Final model saved to {final_dir}")


if __name__ == "__main__":
    main()
