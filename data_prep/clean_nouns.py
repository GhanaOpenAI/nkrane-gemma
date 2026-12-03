"""Build the strict protect list from AfriSpeech/africa-nouns (all_en).

The earlier 500k list was built with only a partial version of this rule; this
script applies it fresh. It also works on AfriSpeech/SFT-base-en-nouns with
``--text-col phrase --count-col frequency``. A phrase is DROPPED when it
contains any of:

  - a pronoun / possessive / demonstrative (curated set + POS PRON)
  - a determiner (POS DET)
  - an adjective (POS ADJ)
  - an adverb (POS ADV)
  - a conjunction (POS CCONJ / SCONJ), auxiliary (AUX), particle (PART),
    interjection (INTJ) or symbol (SYM)
  - the literal word "only"

It is also dropped if it is empty or longer than --max-words tokens. Surviving
phrases are lower-cased, de-duplicated, and ordered by corpus frequency
(total_count). Use --top to cap the output (0 = keep everything).

The rule is intentionally strict: it removes fixed adjective+noun compounds too
("statutory instrument", "mobile money", "civil servant"), because the aim is a
clean head-noun lexicon, not every surface phrase.

Usage:
  python3 data_prep/clean_nouns.py --input /path/africa-nouns-en.parquet \
      --output /tmp/opencode/protect_nouns_clean.tsv
  python3 data_prep/clean_nouns.py --sample 20000      # quick look, top 20k
"""
from __future__ import annotations

import argparse
import collections
import os
import random
import re
import time

DROP_POS_REASON = {
    "PRON": "pronoun",
    "DET": "determiner",
    "ADJ": "adjective",
    "ADV": "adverb",
    "CCONJ": "conjunction",
    "SCONJ": "conjunction",
    "AUX": "auxiliary",
    "PART": "particle",
    "INTJ": "interjection",
    "SYM": "symbol",
}

# spaCy tags "one", "ones", "that", ... as NUM/DET, so keep an explicit list.
PRONOUN_WORDS = {
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those",
    "who", "whom", "whose", "which", "what",
    "someone", "somebody", "something",
    "anyone", "anybody", "anything",
    "everyone", "everybody", "everything",
    "nobody", "nothing", "none", "one", "ones",
}

ALWAYS_DROP = {"only"}

_WS = re.compile(r"\s+")
_EDGE = " .,;:!?\"'`()[]{}<>|/\\"


def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = _WS.sub(" ", s)
    return s.strip(_EDGE)


def load_parquet(path: str, text_col: str, count_col: str):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=[text_col, count_col])
    return table[text_col].to_pylist(), table[count_col].to_pylist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="", help="local parquet path")
    ap.add_argument("--hf-repo", default="AfriSpeech/africa-nouns")
    ap.add_argument("--hf-file", default="data/africa-nouns-en.parquet")
    ap.add_argument("--output", required=True, help="output TSV (phrase<TAB>count)")
    ap.add_argument("--text-col", default="phrase")
    ap.add_argument("--count-col", default="total_count")
    ap.add_argument("--max-words", type=int, default=4)
    ap.add_argument("--min-count", type=float, default=1)
    ap.add_argument("--top", type=int, default=0, help="cap output rows (0 = all)")
    ap.add_argument("--sample", type=int, default=0,
                    help="only process the top-N most frequent phrases (quick look)")
    ap.add_argument("--drop-pos", default=",".join(DROP_POS_REASON),
                    help="comma-separated spaCy POS tags to drop")
    ap.add_argument("--keep-only", action="store_true",
                    help="keep the always-drop words (disable the 'only' rule)")
    ap.add_argument("--drop-known", default="",
                    help="optional nouns_en.txt; drop phrases already known to training")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--n-process", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--report", type=int, default=25, help="examples per section")
    args = ap.parse_args()

    import spacy

    path = args.input
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=args.hf_repo, filename=args.hf_file,
                               repo_type="dataset", local_dir="/tmp/opencode/africa-nouns")
    print(f"[load] {path}", flush=True)
    phrases, counts = load_parquet(path, args.text_col, args.count_col)
    print(f"[load] rows={len(phrases):,}", flush=True)

    drop_pos = {p.strip().upper() for p in args.drop_pos.split(",") if p.strip()}
    always_drop = set() if args.keep_only else ALWAYS_DROP

    # ---- normalize + dedupe ----
    merged: dict[str, float] = {}
    empty = 0
    for ph, c in zip(phrases, counts):
        p = norm(ph)
        if not p:
            empty += 1
            continue
        merged[p] = merged.get(p, 0.0) + float(c or 0.0)
    print(f"[dedupe] unique={len(merged):,} empty={empty:,}", flush=True)

    items = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
    if args.sample:
        items = items[: args.sample]

    # ---- cheap filters before the tagger ----
    reasons: collections.Counter = collections.Counter()
    candidates: list[tuple[str, float]] = []
    too_long = []
    for p, c in items:
        if c < args.min_count:
            reasons["below_min_count"] += 1
            continue
        if len(p.split()) > args.max_words:
            reasons["too_long"] += 1
            too_long.append(p)
            continue
        candidates.append((p, c))
    print(f"[prefilter] tagger_input={len(candidates):,}", flush=True)

    known: set[str] = set()
    if args.drop_known and os.path.exists(args.drop_known):
        with open(args.drop_known, encoding="utf-8") as fh:
            for line in fh:
                known.add(line.split("\t", 1)[0].strip().lower())
        print(f"[known] {len(known):,} training phrases loaded", flush=True)

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    texts = (p for p, _ in candidates)

    kept: list[tuple[str, float]] = []
    dropped_examples: list[tuple[str, str]] = []
    t0 = time.time()
    for i, (doc, (p, c)) in enumerate(zip(nlp.pipe(texts, batch_size=args.batch_size,
                                                   n_process=args.n_process), candidates), 1):
        reason = None
        for tok in doc:
            w = tok.lower_
            if w in always_drop:
                reason = "only"
                break
            if w in PRONOUN_WORDS:
                reason = "pronoun"
                break
            if tok.pos_ in drop_pos:
                reason = DROP_POS_REASON.get(tok.pos_, tok.pos_.lower())
                break
        if reason is None and known and p in known:
            reason = "known"
        if reason:
            reasons[reason] += 1
            if len(dropped_examples) < args.report * 2:
                dropped_examples.append((p, reason))
        else:
            kept.append((p, c))
        if i % 200000 == 0:
            print(f"[tag] {i:,}/{len(candidates):,} ({time.time() - t0:.0f}s)", flush=True)

    kept.sort(key=lambda kv: kv[1], reverse=True)
    if args.top:
        cut = len(kept) - args.top
        if cut > 0:
            reasons["over_top"] = cut
            kept = kept[: args.top]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        for p, c in kept:
            fh.write(f"{p}\t{int(round(c))}\n")

    # ---- report ----
    print("\n=== RESULT ===")
    print(f"output        {args.output}")
    print(f"rows kept     {len(kept):,}")
    total_dropped = sum(v for k, v in reasons.items() if k != "over_top")
    print(f"dropped       {total_dropped:,}")
    for reason, n in reasons.most_common():
        print(f"  {reason:16s} {n:>10,}")

    length_hist = collections.Counter(len(p.split()) for p, _ in kept)
    print("kept word-length histogram:", dict(sorted(length_hist.items())))

    print(f"\nTop {args.report} kept:")
    for p, c in kept[: args.report]:
        print(f"  {int(round(c)):>10,}  {p}")

    print(f"\nDropped examples (up to {args.report}):")
    seen = set()
    shown = 0
    for p, reason in dropped_examples:
        if reason in seen and shown >= args.report:
            continue
        print(f"  [{reason:12s}] {p}")
        shown += 1
        if shown >= args.report:
            break

    probes = ["populations", "mobile money", "statutory instrument", "credit facility",
              "bee colonies", "civil servant", "demographic dividend", "monetary policy"]
    kept_set = {p for p, _ in kept}
    print("\nProbes:")
    for p in probes:
        print(f"  {'KEEP' if p in kept_set else 'drop':4s}  {p}")


if __name__ == "__main__":
    main()
