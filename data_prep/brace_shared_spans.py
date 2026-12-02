import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq

BASE = "/mnt/volume_d2wey28/projects/afrikrane-mt/data/hf"
WORD_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
PREFIX_RE = re.compile(r"^(Translate the text to [^:]+:\s*)(.*)$", re.DOTALL)
EXISTING_SPAN_RE = re.compile(r"(?<!<)<(?!<)[^<>]{1,200}>(?!>)")


def tokenize(text):
    return [(m.group(0), m.group(0).lower(), m.start(), m.end()) for m in WORD_RE.finditer(text or "")]


def insert_spans(text, spans):
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + "<" + text[start:end] + ">" + text[end:]
    return text


def shared_spans(src_text, tgt_text):
    src_tokens = tokenize(src_text)
    tgt_tokens = tokenize(tgt_text)
    if not src_tokens or not tgt_tokens:
        return [], []

    positions = defaultdict(list)
    for j, token in enumerate(tgt_tokens):
        positions[token[1]].append(j)

    matches = {}
    prev_j = -2
    for i, token in enumerate(src_tokens):
        word = token[1]
        choices = positions.get(word)
        if not choices:
            continue
        preferred = prev_j + 1
        j = preferred if preferred in choices else choices[0]
        choices.remove(j)
        matches[i] = j
        prev_j = j

    src_spans = []
    tgt_spans = []
    i = 0
    while i < len(src_tokens):
        if i not in matches:
            i += 1
            continue
        start_i = i
        start_j = matches[i]
        last_i = i
        last_j = start_j
        while (i + 1) in matches:
            next_i = i + 1
            next_j = matches[next_i]
            if next_j != last_j + 1:
                break
            src_gap = src_text[src_tokens[last_i][3]:src_tokens[next_i][2]]
            tgt_gap = tgt_text[tgt_tokens[last_j][3]:tgt_tokens[next_j][2]]
            if src_gap.strip() or tgt_gap.strip():
                break
            last_i = next_i
            last_j = next_j
            i = next_i
        span_len = last_i - start_i + 1
        if span_len >= 2 or len(src_tokens[start_i][1]) >= 4 or src_tokens[start_i][1].isdigit():
            src_spans.append((src_tokens[start_i][2], src_tokens[last_i][3]))
            tgt_spans.append((tgt_tokens[start_j][2], tgt_tokens[last_j][3]))
        i += 1
    return src_spans, tgt_spans


def transform_row(row):
    instruction = row["instruction"] or ""
    response = row["response"] or ""
    match = PREFIX_RE.match(instruction)
    if match:
        prefix, src_text = match.group(1), match.group(2)
    else:
        prefix, src_text = "", instruction
    existing_src = EXISTING_SPAN_RE.findall(src_text)
    existing_tgt = EXISTING_SPAN_RE.findall(response)
    if existing_src or existing_tgt:
        return instruction, response, max(len(existing_src), len(existing_tgt))
    src_spans, tgt_spans = shared_spans(src_text, response)
    if not src_spans:
        return instruction, response, 0
    row["instruction"] = prefix + insert_spans(src_text, src_spans)
    row["response"] = insert_spans(response, tgt_spans)
    return row["instruction"], row["response"], len(src_spans)


def process_file(path):
    table = pq.read_table(path)
    instructions = table.column("instruction").to_pylist()
    responses = table.column("response").to_pylist()
    new_instructions = []
    new_responses = []
    rows_with_spans = 0
    span_count = 0
    for instruction, response in zip(instructions, responses):
        new_instruction, new_response, count = transform_row(
            {"instruction": instruction, "response": response}
        )
        new_instructions.append(new_instruction)
        new_responses.append(new_response)
        if count:
            rows_with_spans += 1
            span_count += count
    idx_i = table.schema.get_field_index("instruction")
    idx_r = table.schema.get_field_index("response")
    table = table.set_column(idx_i, "instruction", pa.array(new_instructions, type=pa.string()))
    table = table.set_column(idx_r, "response", pa.array(new_responses, type=pa.string()))
    pq.write_table(table, path, compression="zstd", compression_level=1)
    return {
        "path": path,
        "rows": len(new_instructions),
        "rows_with_spans": rows_with_spans,
        "spans": span_count,
    }


def sample_only():
    path = os.path.join(BASE, "ghana-small", "data", "twi", "train.parquet")
    table = pq.read_table(path).slice(0, 12).to_pylist()
    for row in table:
        before = (row["instruction"], row["response"])
        new_instruction, new_response, count = transform_row(dict(row))
        print("SPANS", count)
        print("BEFORE", before[0][:240], "=>", before[1][:240])
        print("AFTER ", new_instruction[:240], "=>", new_response[:240])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--roots", default="ghana-small,ghana-large")
    parser.add_argument("--summary", default="/tmp/ghana_bracket_summary.json")
    args = parser.parse_args()

    if args.sample_only:
        sample_only()
        return

    root_names = [name.strip() for name in args.roots.split(",") if name.strip()]
    file_roots = {}
    for root_name in root_names:
        root = os.path.join(BASE, root_name, "data")
        for code in sorted(os.listdir(root)):
            for split in ["train.parquet", "validation.parquet"]:
                file_roots[os.path.join(root, code, split)] = root_name

    files = list(file_roots)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_file, path): path for path in files}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                "FILE_DONE",
                result["path"],
                result["rows"],
                result["rows_with_spans"],
                result["spans"],
                flush=True,
            )

    root_results = defaultdict(lambda: {"files": 0, "rows": 0, "rows_with_spans": 0, "spans": 0})
    for result in results:
        bucket = root_results[file_roots[result["path"]]]
        bucket["files"] += 1
        bucket["rows"] += result["rows"]
        bucket["rows_with_spans"] += result["rows_with_spans"]
        bucket["spans"] += result["spans"]

    summary = {
        "files": len(results),
        "rows": sum(r["rows"] for r in results),
        "rows_with_spans": sum(r["rows_with_spans"] for r in results),
        "spans": sum(r["spans"] for r in results),
        "roots": {name: dict(root_results[name]) for name in root_names},
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for root_name in root_names:
        aggregate = root_results[root_name]
        stats_path = os.path.join(BASE, root_name, "stats.json")
        stats = json.load(open(stats_path, encoding="utf-8"))
        stats["bracket_stats"] = aggregate
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        readme_path = os.path.join(BASE, root_name, "README.md")
        readme = open(readme_path, encoding="utf-8").read()
        section = (
            "\n## Translation control bracketing\n\n"
            "Angle brackets mark words and spans that appear unchanged on both sides of a translation pair. "
            "This is included so the dataset can support training models with explicit translation control: "
            "users can put terminology they do not want translated inside angle brackets, and the model learns to copy it unchanged.\n\n"
            f"Rows with bracketed unchanged spans in this dataset: **{aggregate['rows_with_spans']:,}**. "
            f"Total bracketed spans: **{aggregate['spans']:,}**. "
            "Single-word spans shorter than four characters are left unbracketed; multiword spans and digits are retained.\n"
        )
        marker = "## Translation control bracketing"
        if marker in readme:
            start = readme.index(marker)
            readme = readme[:start].rstrip() + "\n" + section
        else:
            readme = readme.rstrip() + "\n" + section
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme)

    print("BRACKET_DONE", summary, flush=True)


if __name__ == "__main__":
    main()
