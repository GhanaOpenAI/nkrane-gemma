import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import random
import re
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

word_re = re.compile(r"[^\W_]+", re.UNICODE)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", required=True)
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def source_text(row):
    instruction = row["instruction"] or ""
    if ":  " not in instruction:
        return "", ""
    prefix, text = instruction.split(":  ", 1)
    return prefix + ":  ", text


def valid_text(text, max_chars, max_words):
    return bool(text) and len(text) <= max_chars and len(word_re.findall(text)) <= max_words


def doc_key(repo, verse):
    if repo == "jw":
        return verse.split("#", 1)[0]
    if repo.startswith("pristine-sentences"):
        parts = verse.split(":")
        return ":".join(parts[:2])
    if "." not in verse:
        return verse
    return verse.rsplit(".", 1)[0]


def key_order(repo, verse):
    if repo == "jw":
        head, tail = verse.split("#", 1)
        try:
            return head, int(tail)
        except ValueError:
            return head, tail
    if repo.startswith("pristine-sentences"):
        parts = verse.split(":")
        try:
            return ":".join(parts[:2]), int(parts[2])
        except (IndexError, ValueError):
            return verse, 0
    if "." not in verse:
        return verse, 0
    head, tail = verse.rsplit(".", 1)
    try:
        return head, int(tail)
    except ValueError:
        return head, tail


def sample_groups(items, rng, min_n, max_n, weights, max_chars, max_words, target_field):
    i = 0
    while i < len(items):
        size = rng.choices(range(min_n, max_n + 1), weights=weights, k=1)[0]
        group = items[i : i + size]
        while len(group) >= min_n:
            text = "\n".join(x[target_field] for x in group)
            if valid_text(text, max_chars, max_words):
                break
            group = group[:-1]
        if len(group) >= min_n:
            yield group, len(group)
        i += size


def process_file(task):
    root_name, lang, split, path, pivots = task
    table = pq.read_table(path)
    schema = table.schema
    rows = [row for row in table.to_pylist() if row.get("chunk_level") not in {"paragraph", "article"}]
    groups = defaultdict(list)
    for row in rows:
        prefix, src_text = source_text(row)
        if not src_text or not row.get("response"):
            continue
        repo = row.get("source_repo") or ""
        verse = row.get("verse") or ""
        key = (
            split,
            row.get("direction") or "",
            repo,
            row.get("source_variant"),
            row.get("target_variant"),
        )
        groups[key].append(
            {
                "row": row,
                "prefix": prefix,
                "source": src_text,
                "target": row["response"],
                "key": verse,
                "order": key_order(repo, verse),
                "doc": doc_key(repo, verse),
            }
        )

    new_rows = []
    paragraph_dist = Counter()
    article_dist = Counter()
    for key, items in groups.items():
        items.sort(key=lambda x: x["order"])
        seed = hashlib_seed("|".join(str(x) for x in key))
        rng = random.Random(seed)
        by_doc = defaultdict(list)
        for item in items:
            by_doc[item["doc"]].append(item)

        paragraph_groups = []
        for doc_items in by_doc.values():
            doc_items.sort(key=lambda x: x["order"])
            for group, size in sample_groups(doc_items, rng, 2, 5, [1, 3, 4, 2], 1400, 260, "source"):
                src = "\n".join(x["source"] for x in group)
                tgt = "\n".join(x["target"] for x in group)
                if not valid_text(tgt, 1400, 260):
                    continue
                base = dict(group[0]["row"])
                base["verse"] = "+".join(x["key"] for x in group)
                base["instruction"] = group[0]["prefix"] + src
                base["response"] = tgt
                base["chunk_level"] = "paragraph"
                paragraph_groups.append(base)
                paragraph_dist[size] += 1

        article_seeds = defaultdict(list)
        for item in paragraph_groups:
            article_seeds[doc_key(item["source_repo"], item["verse"].split("+", 1)[0])].append(item)
        for doc_paragraphs in article_seeds.values():
            doc_paragraphs.sort(key=lambda x: key_order(x["source_repo"], x["verse"].split("+", 1)[0]))
            for group, size in sample_groups(doc_paragraphs, rng, 3, 8, [1, 2, 3, 3, 2, 1], 3200, 560, "instruction"):
                src = "\n".join(x["instruction"].split(":  ", 1)[1] for x in group)
                tgt = "\n".join(x["response"] for x in group)
                if not valid_text(tgt, 3200, 560):
                    continue
                base = dict(group[0])
                base["verse"] = "+".join(x["verse"] for x in group)
                base["instruction"] = group[0]["instruction"].split(":  ", 1)[0] + ":  " + src
                base["response"] = tgt
                base["chunk_level"] = "article"
                new_rows.append(base)
                article_dist[size] += 1
        new_rows.extend(paragraph_groups)

    final_rows = rows + new_rows
    pq.write_table(pa.Table.from_pylist(final_rows, schema=schema), path, compression="zstd", compression_level=1)

    delta = {"total": 0, "chunk_levels": {}, "configs": {lang: {"train": 0, "validation": 0, "total": 0, "chunk_levels": {}}}}
    for row in new_rows:
        level = row["chunk_level"]
        delta["total"] += 1
        delta["chunk_levels"][level] = delta["chunk_levels"].get(level, 0) + 1
        delta["configs"][lang][split] += 1
        delta["configs"][lang]["total"] += 1
        delta["configs"][lang]["chunk_levels"][level] = delta["configs"][lang]["chunk_levels"].get(level, 0) + 1

    pivot_stats = {p: {"pivot_to_local": 0, "local_to_pivot": 0, "total": 0} for p in pivots}
    for row in final_rows:
        parts = (row.get("direction") or "").split("2")
        if len(parts) != 2:
            continue
        if parts[0] in pivot_stats:
            pivot_stats[parts[0]]["pivot_to_local"] += 1
            pivot_stats[parts[0]]["total"] += 1
        if parts[1] in pivot_stats:
            pivot_stats[parts[1]]["local_to_pivot"] += 1
            pivot_stats[parts[1]]["total"] += 1

    return {
        "root_name": root_name,
        "lang": lang,
        "split": split,
        "delta": delta,
        "pivot_stats": pivot_stats,
        "paragraph_dist": dict(paragraph_dist),
        "article_dist": dict(article_dist),
    }


def hashlib_seed(text):
    import hashlib

    return hashlib.md5(text.encode()).hexdigest()


def patch_card(path, stats, paragraph_dist, article_dist):
    text = open(path, encoding="utf-8").read()
    text = text.replace(
        "Multi-scale parallel corpus with original text case preserved.",
        "Multi-scale parallel corpus with original text case preserved. Bracketing is applied to verse/sentence rows before grouping, and paragraph/article rows inherit those brackets without re-bracketing.",
    )
    text = re.sub(r"Total rows: \*\*[\d,]+\*\*", f"Total rows: **{stats['total']['total']:,}**", text)
    text = re.sub(r"Train rows: \*\*[\d,]+\*\*", f"Train rows: **{stats['total']['train']:,}**", text)
    text = re.sub(r"Validation rows: \*\*[\d,]+\*\*", f"Validation rows: **{stats['total']['validation']:,}**", text)
    text = re.sub(
        r"Rows by chunk level: [^\n]+",
        "Rows by chunk level: " + ", ".join(f"`{k}` {v:,}" for k, v in sorted(stats["chunk_levels"].items())) + ".",
        text,
    )
    text = re.sub(r"\n## Multi-scale grouping details\n.*?(?=\n## |\Z)", "\n", text, flags=re.S)
    text += "\n## Multi-scale grouping details\n\n"
    text += "Paragraphs are variable-length groups of 2-5 adjacent bracketed sentences/verses, capped at 1,400 characters/260 words. Articles are variable-length groups of 3-8 adjacent paragraphs, capped at 3,200 characters/560 words.\n\n"
    text += "Observed paragraph sentence counts: " + ", ".join(f"{k} {v:,}" for k, v in sorted(paragraph_dist.items())) + ".\n\n"
    text += "Observed article paragraph counts: " + ", ".join(f"{k} {v:,}" for k, v in sorted(article_dist.items())) + ".\n"
    pivot_stats = stats.get("pivot_stats", {})
    if pivot_stats:
        text += "\n## Pivot direction stats\n\nCounts include all chunk levels and both train/validation splits.\n\n"
        text += "| pivot | pivot to local rows | local to pivot rows | total |\n|---|---:|---:|---:|\n"
        for pivot, s in pivot_stats.items():
            text += f"| `{pivot}` | {s['pivot_to_local']:,} | {s['local_to_pivot']:,} | {s['total']:,} |\n"
    open(path, "w", encoding="utf-8").write(text)


args = parse_args()
roots = [r.strip() for r in args.roots.split(",") if r.strip()]
tasks = []
for root_name in roots:
    pivots = ["en", "zh"] if "ghana" in root_name else ["en", "fr", "pt", "ar", "zh"]
    data_root = os.path.join("/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf", root_name, "data")
    for lang in sorted(os.listdir(data_root)):
        for split in ["train", "validation"]:
            path = os.path.join(data_root, lang, f"{split}.parquet")
            if os.path.exists(path):
                tasks.append((root_name, lang, split, path, pivots))

all_stats = {}
for root_name in roots:
    root = os.path.join("/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf", root_name)
    stats = json.load(open(os.path.join(root, "stats.json"), encoding="utf-8"))
    pivots = ["en", "zh"] if "ghana" in root_name else ["en", "fr", "pt", "ar", "zh"]
    stats["pivot_stats"] = {p: {"pivot_to_local": 0, "local_to_pivot": 0, "total": 0} for p in pivots}
    all_stats[root_name] = stats

paragraph_dist = defaultdict(Counter)
article_dist = defaultdict(Counter)
with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as executor:
    futures = [executor.submit(process_file, task) for task in tasks]
    for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
        result = future.result()
        stats = all_stats[result["root_name"]]
        delta = result["delta"]
        stats["total"]["train"] += delta["configs"][result["lang"]]["train"]
        stats["total"]["validation"] += delta["configs"][result["lang"]]["validation"]
        stats["total"]["total"] += delta["total"]
        for level, count in delta["chunk_levels"].items():
            stats["chunk_levels"][level] = stats["chunk_levels"].get(level, 0) + count
        cfg = stats["configs"].setdefault(
            result["lang"], {"train": 0, "validation": 0, "total": 0, "repos": [], "source_codes": [], "chunk_levels": {}}
        )
        cfg["train"] += delta["configs"][result["lang"]]["train"]
        cfg["validation"] += delta["configs"][result["lang"]]["validation"]
        cfg["total"] += delta["configs"][result["lang"]]["total"]
        for level, count in delta["configs"][result["lang"]]["chunk_levels"].items():
            cfg["chunk_levels"][level] = cfg["chunk_levels"].get(level, 0) + count
        for pivot, counts in result["pivot_stats"].items():
            for field in ["pivot_to_local", "local_to_pivot", "total"]:
                stats["pivot_stats"][pivot][field] += counts[field]
        for size, count in result["paragraph_dist"].items():
            paragraph_dist[result["root_name"]][int(size)] += count
        for size, count in result["article_dist"].items():
            article_dist[result["root_name"]][int(size)] += count
        if i % 100 == 0:
            print("FILE_DONE", i, "/", len(tasks), flush=True)

summary = {}
for root_name in roots:
    root = os.path.join("/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf", root_name)
    stats = all_stats[root_name]
    json.dump(stats, open(os.path.join(root, "stats.json"), "w", encoding="utf-8"), indent=2)
    patch_card(os.path.join(root, "README.md"), stats, paragraph_dist[root_name], article_dist[root_name])
    summary[root_name] = {
        "added": stats["total"]["total"],
        "paragraph_sizes": dict(paragraph_dist[root_name]),
        "article_paragraph_counts": dict(article_dist[root_name]),
    }
print("DONE", json.dumps(summary), flush=True)
