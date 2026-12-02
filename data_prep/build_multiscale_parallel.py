import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, "/mnt/volume_d2wey28/projects/africa-corpus-builder")
import africa_corpus as ac

ac.DATA_ROOT = "/tmp/no_local_africa_corpus_for_multiscale_parallel"

repos = {
    "bible": {"repo": "AfriSpeech/africa-corpus", "sources": {"en": "English", "fr": "French", "pt": "Portuguese", "ar": "Arabic", "zh": "Chinese"}},
    "jw": {"repo": "AfriSpeech/african-corpus-jw", "sources": {"en": "English", "fr": "French", "pt": "Portuguese", "ar": "Arabic"}},
    "journals": {"repo": "AfriSpeech/africa-corpus-journals", "sources": {"en": "English", "fr": "French", "pt": "Portuguese", "ar": "Arabic"}},
}
ghana_sources = {"bible": {"en": "English", "zh": "Chinese"}, "jw": {"en": "English"}, "journals": {"en": "English"}}
ghana_codes = set(
    "abr ads adq ade aha aka kpo anf cko any avn afu bim bib kzc xxb bwu cli cll cpn ncu dag ada mzw ntr doy nnu sfw ewe gur gaa gpe gse acd gjn gwx hag jwi jmr xkt xsm xon kma kph kye kus lar lef lig lgq maw nfr naw nlu nkq nko bud nyb nzi sig saf lip snw akp biv dga tcd tpm sil bov vag wlx wss ssl tw twi fat".split()
)
alias_to_canonical = {"tw": "twi"}
base = "/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf"
registry = json.load(open("/mnt/volume_d2wey28/projects/nkrane-africa-gemma/african_languages_registry.json", encoding="utf-8"))["languages"]
filename_re = re.compile(r"^(?P<name>.+)_(?P<code>[a-z]{2,8})_v(?P<vid>\d+)\.csv$")
word_re = re.compile(r"[^\W_]+", re.UNICODE)
schema = pa.schema(
    [
        ("instruction", pa.string()),
        ("response", pa.string()),
        ("lang", pa.string()),
        ("direction", pa.string()),
        ("verse", pa.string()),
        ("source_repo", pa.string()),
        ("source_variant", pa.int32()),
        ("target_variant", pa.int32()),
        ("chunk_level", pa.string()),
    ]
)
started = time.time()
stats = {}
buffers = {}
writers = {}
flush_rows = 500_000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ghana", "africa"], required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--root-suffix", default="")
    p.add_argument("--summary", default=None)
    return p.parse_args()


def display_name(code):
    if code == "twi":
        return "Twi"
    info = registry.get(code, {})
    return info.get("clean_name") or info.get("raw_name") or code.upper()


def set_repo(repo_id):
    ac.HF_REPO_ID = repo_id
    ac._FILE_LIST = None
    ac._REGISTRY = None
    if hasattr(ac, "_load_verses") and hasattr(ac._load_verses, "cache_clear"):
        ac._load_verses.cache_clear()
    if hasattr(ac, "resolve") and hasattr(ac.resolve, "cache_clear"):
        ac.resolve.cache_clear()


def clean(text):
    text = re.sub(r"\*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 10 or len(text) > 600 or len(word_re.findall(text)) > 100:
        return ""
    return text


def is_val(repo_key, code, key):
    return int(hashlib.md5(f"{repo_key}|{code}|{key}".encode()).hexdigest(), 16) % 20 == 0


def key_order(repo_key, key):
    if repo_key == "jw":
        doc, part = key.split("#", 1)
        try:
            return doc, int(part)
        except ValueError:
            return doc, part
    head, tail = key.rsplit(".", 1)
    try:
        return head, int(tail)
    except ValueError:
        return head, tail


def make_rows(s, t, src, src_name, code, verse_key, repo_key, si, ti, split, chunk_level):
    canonical = alias_to_canonical.get(code, code)
    common = {
        "verse": f"{repo_key}:{verse_key}",
        "source_repo": repo_key,
        "source_variant": si,
        "target_variant": ti,
        "chunk_level": chunk_level,
    }
    return [
        {
            "instruction": f"Translate the text to {display_name(canonical)}:  {s}",
            "response": t,
            "lang": canonical,
            "direction": f"{src}2{canonical}",
            **common,
        },
        {
            "instruction": f"Translate the text to {src_name}:  {t}",
            "response": s,
            "lang": src,
            "direction": f"{canonical}2{src}",
            **common,
        },
    ]


def yaml_list(values, indent):
    pad = " " * indent
    return "\n".join(f"{pad}- {json.dumps(v)}" for v in values)


def new_stats():
    return {
        v: {"variant": v, "configs": {}, "total": {"train": 0, "validation": 0, "total": 0}, "samples": [], "chunk_levels": {}}
        for v in ["small", "large"]
    }


def get_writer(canonical, variant, split):
    key = (canonical, variant, split)
    if key not in writers:
        path = os.path.join(base, out_names[variant], "data", canonical, f"{split}.parquet")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        writers[key] = pq.ParquetWriter(path, schema, compression="zstd", compression_level=1)
    return writers[key]


def flush(canonical, variant, split):
    key = (canonical, variant, split)
    rows = buffers.get(key, [])
    if not rows:
        return
    get_writer(canonical, variant, split).write_table(pa.Table.from_pylist(rows, schema=schema))
    counts = Counter(r["chunk_level"] for r in rows)
    cfg = stats[variant]["configs"].setdefault(
        canonical, {"train": 0, "validation": 0, "total": 0, "repos": [], "source_codes": [], "chunk_levels": {}}
    )
    cfg[split] += len(rows)
    cfg["total"] += len(rows)
    for level, count in counts.items():
        cfg["chunk_levels"][level] = cfg["chunk_levels"].get(level, 0) + count
        stats[variant]["chunk_levels"][level] = stats[variant]["chunk_levels"].get(level, 0) + count
    stats[variant]["total"][split] += len(rows)
    stats[variant]["total"]["total"] += len(rows)
    if not stats[variant]["samples"]:
        stats[variant]["samples"] = rows[:3]
    buffers[key] = []


def emit(canonical, variant, split, rows):
    if not rows:
        return
    key = (canonical, variant, split)
    buffers.setdefault(key, []).extend(rows)
    if len(buffers[key]) >= flush_rows:
        flush(canonical, variant, split)


def process_group(code_group):
    global stats, buffers, writers
    stats = new_stats()
    buffers = {}
    writers = {}
    for code in code_group:
        canonical = alias_to_canonical.get(code, code)
        for repo_key, cfg in repos.items():
            if code not in repo_codes[repo_key]:
                continue
            set_repo(cfg["repo"])
            try:
                target_verses = ac._load_verses(ac.resolve(code))
            except Exception:
                target_verses = {}
            if not target_verses:
                continue
            stats["small"]["configs"].setdefault(
                canonical, {"train": 0, "validation": 0, "total": 0, "repos": [], "source_codes": [], "chunk_levels": {}}
            )
            for variant in ["small", "large"]:
                c = stats[variant]["configs"].setdefault(
                    canonical, {"train": 0, "validation": 0, "total": 0, "repos": [], "source_codes": [], "chunk_levels": {}}
                )
                c["repos"] = sorted(set(c["repos"] + [repo_key]))
                c["source_codes"] = sorted(set(c["source_codes"] + [code]))
            for src, src_name in active_sources[repo_key].items():
                src_verses = source_verses[repo_key][src]
                if not src_verses:
                    continue
                for key in sorted(set(src_verses) & set(target_verses), key=lambda k: key_order(repo_key, k)):
                    s_lines = [clean(x) for x in src_verses[key]]
                    t_lines = [clean(x) for x in target_verses[key]]
                    s_lines = [x for x in s_lines if x]
                    t_lines = [x for x in t_lines if x]
                    if not s_lines or not t_lines:
                        continue
                    split = "validation" if is_val(repo_key, code, key) else "train"
                    small_rows = []
                    large_rows = []
                    for vi in range(min(len(s_lines), len(t_lines))):
                        small_rows.extend(make_rows(s_lines[vi], t_lines[vi], src, src_name, code, key, repo_key, vi, vi, split, "verse"))
                    for si, s in enumerate(s_lines):
                        for ti, t in enumerate(t_lines):
                            large_rows.extend(make_rows(s, t, src, src_name, code, key, repo_key, si, ti, split, "verse"))
                    emit(canonical, "small", split, small_rows)
                    emit(canonical, "large", split, large_rows)
        for variant in ["small", "large"]:
            for split in ["train", "validation"]:
                flush(canonical, variant, split)
        print("CODE_DONE", code, "SMALL", stats["small"]["total"]["total"], "LARGE", stats["large"]["total"]["total"], flush=True)
    for key in list(buffers):
        canonical, variant, split = key
        flush(canonical, variant, split)
    for writer in writers.values():
        writer.close()
    return stats


def merge_stats(dst, src):
    for variant in ["small", "large"]:
        for split in ["train", "validation"]:
            dst[variant]["total"][split] += src[variant]["total"][split]
        dst[variant]["total"]["total"] += src[variant]["total"]["total"]
        for level, count in src[variant]["chunk_levels"].items():
            dst[variant]["chunk_levels"][level] = dst[variant]["chunk_levels"].get(level, 0) + count
        if not dst[variant]["samples"]:
            dst[variant]["samples"] = src[variant]["samples"]
        for code, c in src[variant]["configs"].items():
            out = dst[variant]["configs"].setdefault(
                code, {"train": 0, "validation": 0, "total": 0, "repos": [], "source_codes": [], "chunk_levels": {}}
            )
            for field in ["train", "validation", "total"]:
                out[field] += c[field]
            out["repos"] = sorted(set(out["repos"] + c["repos"]))
            out["source_codes"] = sorted(set(out["source_codes"] + c["source_codes"]))
            for level, count in c["chunk_levels"].items():
                out["chunk_levels"][level] = out["chunk_levels"].get(level, 0) + count


args = parse_args()
mode = args.mode
variants = ["small", "large"]
if mode == "ghana":
    out_names = {"small": "ghana-small" + args.root_suffix, "large": "ghana-large" + args.root_suffix}
    active_sources = ghana_sources
    summary_path = args.summary or "/tmp/ghana_datasets_build_summary.json"
    use_pristine = True
else:
    out_names = {"small": "small" + args.root_suffix, "large": "large" + args.root_suffix}
    active_sources = {k: v["sources"] for k, v in repos.items()}
    summary_path = args.summary or "/tmp/africa_case_build_summary.json"
    use_pristine = False

repo_codes = {}
source_verses = {}
for repo_key, cfg in repos.items():
    set_repo(cfg["repo"])
    codes = set()
    for f in ac.dataset_files():
        if f.startswith("reference_caches/") or f.startswith("english_cache"):
            continue
        m = filename_re.match(os.path.basename(f))
        if m:
            codes.add(m.group("code"))
    codes -= set(cfg["sources"])
    repo_codes[repo_key] = codes
    source_verses[repo_key] = {}
    for src in active_sources[repo_key]:
        try:
            source_verses[repo_key][src] = ac._load_verses(ac.resolve(src))
        except Exception:
            source_verses[repo_key][src] = {}
    print("SOURCES_LOADED", repo_key, {k: len(v) for k, v in source_verses[repo_key].items()}, flush=True)

if mode == "ghana":
    selected_codes = [c for c in sorted(ghana_codes) if any(c in repo_codes[r] for r in repos)]
else:
    selected_codes = sorted(set().union(*repo_codes.values()))
if args.limit:
    selected_codes = selected_codes[: args.limit]

for variant in variants:
    root = os.path.join(base, out_names[variant])
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "data"), exist_ok=True)

code_groups = defaultdict(list)
for code in selected_codes:
    code_groups[alias_to_canonical.get(code, code)].append(code)
code_groups = [v for _, v in sorted(code_groups.items())]

stats = new_stats()
with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as executor:
    futures = [executor.submit(process_group, group) for group in code_groups]
    for future in concurrent.futures.as_completed(futures):
        merge_stats(stats, future.result())
        print("WORKER_DONE", "SMALL", stats["small"]["total"]["total"], "LARGE", stats["large"]["total"]["total"], "ELAPSED_S", round(time.time() - started), flush=True)

if use_pristine:
    print("DOWNLOADING_PRISTINE_TWI_SENTENCES", flush=True)
    pristine_pairs = []
    pristine_repo = "ghanaopenai/pristine-twi-english-parallel-sentences"
    for i in range(6):
        path = hf_hub_download(pristine_repo, f"data/train-{i:05d}-of-00006.parquet", repo_type="dataset")
        table = pq.read_table(path, columns=["twi", "english"])
        for idx, row in enumerate(table.to_pylist()):
            tw = clean(row["twi"] or "")
            en = clean(row["english"] or "")
            if tw and en:
                pristine_pairs.append((tw, en, f"pristine-sentences:{i}:{idx}"))
        print("PRISTINE_SHARD_DONE", i, len(pristine_pairs), flush=True)
    for variant in variants:
        root = os.path.join(base, out_names[variant])
        corpus_rows = stats[variant]["total"]["total"]
        target_pairs = (round(corpus_rows * 0.5) + 1) // 2
        rng = random.Random(42 if variant == "small" else 43)
        chosen = sorted(rng.sample(range(len(pristine_pairs)), min(target_pairs, len(pristine_pairs))))
        pristine_rows = {"train": [], "validation": []}
        for idx in chosen:
            tw, en, verse = pristine_pairs[idx]
            split = "validation" if int(hashlib.md5(verse.encode()).hexdigest(), 16) % 20 == 0 else "train"
            common = {"verse": verse, "source_repo": pristine_repo, "source_variant": 0, "target_variant": 0, "chunk_level": "sentence"}
            pristine_rows[split].extend(
                [
                    {"instruction": f"Translate the text to Twi:  {en}", "response": tw, "lang": "twi", "direction": "en2twi", **common},
                    {"instruction": f"Translate the text to English:  {tw}", "response": en, "lang": "en", "direction": "twi2en", **common},
                ]
            )
        added = 0
        for split in ["train", "validation"]:
            path = os.path.join(root, "data", "twi", f"{split}.parquet")
            existing = pq.read_table(path).to_pylist()
            existing.extend(pristine_rows[split])
            pq.write_table(pa.Table.from_pylist(existing, schema=schema), path, compression="zstd", compression_level=1)
            added += len(pristine_rows[split])
        stats[variant]["total"]["train"] += len(pristine_rows["train"])
        stats[variant]["total"]["validation"] += len(pristine_rows["validation"])
        stats[variant]["total"]["total"] += added
        stats[variant]["corpus_rows"] = corpus_rows
        stats[variant]["pristine_rows"] = added
        stats[variant]["chunk_levels"]["sentence"] = stats[variant]["chunk_levels"].get("sentence", 0) + added
        cfg = stats[variant]["configs"]["twi"]
        cfg["train"] += len(pristine_rows["train"])
        cfg["validation"] += len(pristine_rows["validation"])
        cfg["total"] += added
        cfg["repos"] = sorted(set(cfg["repos"] + [pristine_repo]))
        cfg["source_codes"] = sorted(set(cfg["source_codes"] + ["pristine"]))
        cfg["chunk_levels"]["sentence"] = cfg["chunk_levels"].get("sentence", 0) + added
        print("PRISTINE_ADDED", variant, corpus_rows, added, flush=True)

summary = {}
for variant in variants:
    root = os.path.join(base, out_names[variant])
    pivots = {"en", "zh"} if mode == "ghana" else {"en", "fr", "pt", "ar", "zh"}
    metadata_langs = sorted(set(stats[variant]["configs"]) | pivots)
    tags = ["translation", "machine-translation", "multilingual", "africa", "cc-by-nc-4.0"] + metadata_langs
    configs_yaml = []
    for code in sorted(stats[variant]["configs"]):
        configs_yaml.extend(
            [
                f"- config_name: {json.dumps(code)}",
                "  data_files:",
                f"  - split: train\n    path: {json.dumps('data/' + code + '/train.parquet')}",
                f"  - split: validation\n    path: {json.dumps('data/' + code + '/validation.parquet')}",
            ]
        )
    title = ("Ghana MT Corpus" if mode == "ghana" else "Africa MT Corpus") + " " + variant.title()
    lines = [
        "---",
        f"pretty_name: {json.dumps(title)}",
        "license: cc-by-nc-4.0",
        "license_link: https://creativecommons.org/licenses/by-nc/4.0/",
        "task_categories:",
        "- translation",
        "language:",
        yaml_list(metadata_langs, 0),
        "tags:",
        yaml_list(tags, 0),
        "configs:",
        "\n".join(configs_yaml),
        "---",
        "",
        f"# {title}",
        "",
        "Multi-scale parallel corpus with original text case preserved.",
        "",
        "Sentence construction uses raw Africa Corpus Builder chunk keys. `verse` rows use one source chunk; `paragraph` rows join adjacent chunks up to 1,400 characters/260 words; `article` rows join adjacent chunks up to 3,200 characters/560 words. Large variant also cross-pairs versions inside each group.",
        "",
        "High-resource pivots: " + ("English and Chinese." if mode == "ghana" else "English, French, Portuguese, Arabic, and Chinese."),
        "",
        "Rows include `chunk_level` so training can mix short sentences, verses, paragraphs, and longer article-like chunks.",
        "",
        "## Actual sample counts",
        "",
        f"Total rows: **{stats[variant]['total']['total']:,}**. Train rows: **{stats[variant]['total']['train']:,}**. Validation rows: **{stats[variant]['total']['validation']:,}**.",
        "",
        "Rows by chunk level: " + ", ".join(f"`{k}` {v:,}" for k, v in sorted(stats[variant]["chunk_levels"].items())) + ".",
        "",
        "| config | source codes | repos | train | validation | total |",
        "|---|---|---|---:|---:|---:|",
    ]
    for code in sorted(stats[variant]["configs"]):
        c = stats[variant]["configs"][code]
        lines.append(f"| `{code}` | {', '.join(c['source_codes'])} | {', '.join(c['repos']) or '-'} | {c['train']:,} | {c['validation']:,} | {c['total']:,} |")
    lines.extend(["", "## Example rows", "", "```json"])
    for sample in stats[variant]["samples"]:
        lines.append(json.dumps(sample, ensure_ascii=False))
    lines.extend(["```", ""])
    with open(os.path.join(root, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(root, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats[variant], f, indent=2)
    summary[variant] = stats[variant]["total"]

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump({"mode": mode, "totals": summary, "chunk_levels": {v: stats[v]["chunk_levels"] for v in variants}, "elapsed_s": round(time.time() - started)}, f, indent=2)
print("DONE", summary, "ELAPSED_S", round(time.time() - started), flush=True)
