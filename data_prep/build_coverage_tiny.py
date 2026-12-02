import argparse
import glob
import heapq
import json
import multiprocessing as mp
import os
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


TOKEN_RE = re.compile(r"\S+", re.UNICODE)


def token_set(text):
    return set(TOKEN_RE.findall(text or ""))


def cast_large_strings(table):
    for index, field in enumerate(table.schema):
        if pa.types.is_string(field.type):
            table = table.set_column(index, field.name, pc.cast(table.column(index), pa.large_string()))
    return table


def cover_file(label, src_path, out_path):
    full = cast_large_strings(pq.read_table(src_path))
    insts = full["instruction"].to_pylist()
    resps = full["response"].to_pylist()
    row_inst = [token_set(i) for i in insts]
    row_resp = [token_set(r) for r in resps]
    inst_inv = defaultdict(list)
    resp_inv = defaultdict(list)
    for idx, toks in enumerate(row_inst):
        for tok in toks:
            inst_inv[tok].append(idx)
    for idx, toks in enumerate(row_resp):
        for tok in toks:
            resp_inv[tok].append(idx)
    uncovered_inst = set(inst_inv)
    uncovered_resp = set(resp_inv)
    inst_total = max(1, len(uncovered_inst))
    resp_total = max(1, len(uncovered_resp))
    inst_counts = [len(toks) for toks in row_inst]
    resp_counts = [len(toks) for toks in row_resp]
    heap = [(-(resp_counts[idx] * inst_total + inst_counts[idx] * resp_total), idx) for idx in range(len(row_inst))]
    heapq.heapify(heap)
    selected = []
    while uncovered_inst or uncovered_resp:
        if not heap:
            raise RuntimeError(f"No rows left to cover tokens for {label}")
        _, idx = heapq.heappop(heap)
        exact_inst = sum(1 for tok in row_inst[idx] if tok in uncovered_inst)
        exact_resp = sum(1 for tok in row_resp[idx] if tok in uncovered_resp)
        if exact_inst == 0 and exact_resp == 0:
            continue
        exact_score = exact_resp * inst_total + exact_inst * resp_total
        if exact_score < resp_counts[idx] * inst_total + inst_counts[idx] * resp_total:
            inst_counts[idx] = exact_inst
            resp_counts[idx] = exact_resp
            heapq.heappush(heap, (-exact_score, idx))
            continue
        selected.append(idx)
        for tok in row_resp[idx]:
            if tok in uncovered_resp:
                uncovered_resp.remove(tok)
                for other in resp_inv[tok]:
                    resp_counts[other] -= 1
        for tok in row_inst[idx]:
            if tok in uncovered_inst:
                uncovered_inst.remove(tok)
                for other in inst_inv[tok]:
                    inst_counts[other] -= 1
    selected.sort()
    subset = full.take(pa.array(selected, type=pa.int64()))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pq.write_table(subset, out_path, compression="zstd")
    return {
        "source_rows": len(full),
        "selected_rows": len(selected),
        "unique_instruction_words": len(inst_inv),
        "unique_response_words": len(resp_inv),
        "covered_instruction_words": len(inst_inv) - len(uncovered_inst),
        "covered_response_words": len(resp_inv) - len(uncovered_resp),
        "source_file": src_path,
        "output_file": out_path,
    }


def build_one(args):
    lang, src_train, src_val, out_train, out_val = args
    train_stats = cover_file(f"{lang}/train", src_train, out_train)
    val_stats = cover_file(f"{lang}/validation", src_val, out_val)
    result = {
        "lang": lang,
        "source_rows": train_stats["source_rows"],
        "selected_rows": train_stats["selected_rows"],
        "unique_instruction_words": train_stats["unique_instruction_words"],
        "unique_response_words": train_stats["unique_response_words"],
        "covered_instruction_words": train_stats["covered_instruction_words"],
        "covered_response_words": train_stats["covered_response_words"],
        "validation_source_rows": val_stats["source_rows"],
        "validation_selected_rows": val_stats["selected_rows"],
        "validation_unique_instruction_words": val_stats["unique_instruction_words"],
        "validation_unique_response_words": val_stats["unique_response_words"],
        "source_train": src_train,
        "output_train": out_train,
    }
    with open(os.path.join(os.path.dirname(out_train), "stats.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def build_validation_only(task):
    lang, src_train, src_val, out_train, out_val = task
    val_stats = cover_file(f"{lang}/validation", src_val, out_val)
    stats_path = os.path.join(os.path.dirname(out_train), "stats.json")
    with open(stats_path, "r", encoding="utf-8") as f:
        result = json.load(f)
    result["validation_source_rows"] = val_stats["source_rows"]
    result["validation_selected_rows"] = val_stats["selected_rows"]
    result["validation_unique_instruction_words"] = val_stats["unique_instruction_words"]
    result["validation_unique_response_words"] = val_stats["unique_response_words"]
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(os.path.dirname(out_train), "validation_done.json"), "w", encoding="utf-8") as f:
        json.dump({"lang": lang, "validation_selected_rows": val_stats["selected_rows"]}, f, indent=2)
    return result


def compute_pivot_stats(root, pivots):
    stats = {}
    for pivot in pivots:
        pivot_to_local = 0
        local_to_pivot = 0
        for path in glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True):
            directions = pq.read_table(path, columns=["direction"])["direction"]
            for direction in directions.to_pylist():
                direction = direction or ""
                if direction.startswith(pivot + "2"):
                    pivot_to_local += 1
                elif direction.endswith("2" + pivot):
                    local_to_pivot += 1
        stats[pivot] = {
            "pivot_to_local": pivot_to_local,
            "local_to_pivot": local_to_pivot,
            "total": pivot_to_local + local_to_pivot,
        }
    return stats


def make_card(root, stats, pivot_stats, title, source_repo):
    configs = sorted(item["lang"] for item in stats)
    train_rows = sum(item["selected_rows"] for item in stats)
    source_rows = sum(item["source_rows"] for item in stats)
    unique_instruction_words = sum(item["unique_instruction_words"] for item in stats)
    unique_response_words = sum(item["unique_response_words"] for item in stats)
    val_rows = 0
    for path in glob.glob(os.path.join(root, "**", "validation.parquet"), recursive=True):
        val_rows += pq.ParquetFile(path).metadata.num_rows
    lines = [
        "---",
        "license: cc-by-nc-4.0",
        "task_categories:",
        "- translation",
        "language_ids:",
    ]
    lines.extend(f"- {lang}" for lang in configs)
    lines.extend([
        "dataset_info:",
        "  configs:",
    ])
    for lang in configs:
        lines.extend([
            f"  - config_name: {lang}",
            f"    data_files:",
            f"    - split: train",
            f"      path: data/{lang}/train.parquet",
            f"    - split: validation",
            f"      path: data/{lang}/validation.parquet",
        ])
    lines.extend([
        "---",
        "",
        f"# {title}",
        "",
        f"This dataset is a reduced, word-coverage-preserving subset of `{source_repo}`.",
        "For each language config, rows were selected greedily until every unique whitespace-delimited word in the response side was covered across responses and every unique whitespace-delimited word in the instruction side was covered across instructions.",
        "Case and punctuation are preserved; the selection is near-minimal rather than provably optimal because minimum set cover is NP-hard.",
        "",
        f"Total source rows: **{source_rows:,}**.",
        f"Selected train rows: **{train_rows:,}**.",
        f"Validation rows: **{val_rows:,}**.",
        f"Unique instruction words covered: **{unique_instruction_words:,}** across all configs.",
        f"Unique response words covered: **{unique_response_words:,}** across all configs.",
        "",
        "## Per-language coverage",
        "",
        "| config | source rows | selected rows | unique instruction words | covered instruction words | unique response words | covered response words |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for item in sorted(stats, key=lambda x: x["lang"]):
        lines.append(f"| `{item['lang']}` | {item['source_rows']:,} | {item['selected_rows']:,} | {item['unique_instruction_words']:,} | {item['covered_instruction_words']:,} | {item['unique_response_words']:,} | {item['covered_response_words']:,} |")
    lines.extend([
        "",
        "## Translation control bracketing",
        "",
        "Angle brackets mark words and spans that appear unchanged on both sides of a translation pair. This is included so the dataset can support training models with explicit translation control: users can put terminology they do not want translated inside angle brackets, and the model learns to copy it unchanged.",
        "",
        "## Pivot direction stats",
        "",
        "Counts include selected train rows and validation rows.",
        "",
        "| pivot | pivot to local rows | local to pivot rows | total |",
        "|---|---:|---:|---:|",
    ])
    for pivot, vals in pivot_stats.items():
        lines.append(f"| `{pivot}` | {vals['pivot_to_local']:,} | {vals['local_to_pivot']:,} | {vals['total']:,} |")
    with open(os.path.join(root, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(root, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({"coverage": stats, "pivot_stats": pivot_stats}, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", default="/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf/ghana-small/data")
    parser.add_argument("--out-root", default="/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf/ghana-tiny")
    parser.add_argument("--pivots", default="en,zh")
    parser.add_argument("--title", default="Ghana MT Tiny")
    parser.add_argument("--source-repo", default="ghanaopenai/ghana-mt-corpus-small")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--langs", default="")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()

    if args.finalize:
        stats = []
        for path in glob.glob(os.path.join(args.out_root, "data", "*", "stats.json")):
            with open(path, "r", encoding="utf-8") as f:
                stats.append(json.load(f))
        stats.sort(key=lambda x: x["lang"])
        pivots = [p.strip() for p in args.pivots.split(",") if p.strip()]
        pivot_stats = compute_pivot_stats(os.path.join(args.out_root, "data"), pivots)
        make_card(args.out_root, stats, pivot_stats, args.title, args.source_repo)
        print("COVERAGE_DONE", json.dumps({
            "configs": len(stats),
            "source_rows": sum(x["source_rows"] for x in stats),
            "selected_rows": sum(x["selected_rows"] for x in stats),
            "pivot_stats": pivot_stats,
        }), flush=True)
        return

    wanted = {x.strip() for x in args.langs.split(",") if x.strip()}
    tasks = []
    for train_path in sorted(glob.glob(os.path.join(args.src_root, "*", "train.parquet"))):
        lang = os.path.basename(os.path.dirname(train_path))
        if wanted and lang not in wanted:
            continue
        val_path = os.path.join(args.src_root, lang, "validation.parquet")
        out_train = os.path.join(args.out_root, "data", lang, "train.parquet")
        out_val = os.path.join(args.out_root, "data", lang, "validation.parquet")
        tasks.append((lang, train_path, val_path, out_train, out_val))

    worker_fn = build_validation_only if args.validation_only else build_one
    stats = []
    done = set()
    pending = list(tasks)
    pool_failures = 0
    while pending:
        if args.workers <= 1 or pool_failures >= 2:
            print(f"RUNNING_SEQUENTIAL remaining={len(pending)}", flush=True)
            for task in pending:
                result = worker_fn(task)
                stats.append(result)
                done.add(task[0])
                print("LANG_DONE", result["lang"], result["selected_rows"], "/", result["source_rows"], flush=True)
            pending = []
            break
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(worker_fn, task): task for task in pending}
            try:
                for future in as_completed(futures):
                    task = futures[future]
                    result = future.result()
                    stats.append(result)
                    done.add(task[0])
                    pending.remove(task)
                    print("LANG_DONE", result["lang"], result["selected_rows"], "/", result["source_rows"], flush=True)
            except Exception as e:
                pool_failures += 1
                print(f"POOL_RESTART {pool_failures}: {e}", flush=True)
                pending = [task for task in tasks if task[0] not in done]

    print(f"WORKER_DONE langs={len(done)}", flush=True)
    if wanted:
        return

    stats.sort(key=lambda x: x["lang"])
    pivots = [p.strip() for p in args.pivots.split(",") if p.strip()]
    pivot_stats = compute_pivot_stats(os.path.join(args.out_root, "data"), pivots)
    make_card(args.out_root, stats, pivot_stats, args.title, args.source_repo)
    print("COVERAGE_DONE", json.dumps({
        "configs": len(stats),
        "source_rows": sum(x["source_rows"] for x in stats),
        "selected_rows": sum(x["selected_rows"] for x in stats),
        "pivot_stats": pivot_stats,
    }), flush=True)


if __name__ == "__main__":
    main()
