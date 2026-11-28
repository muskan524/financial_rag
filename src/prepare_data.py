"""Convert the raw FinQA JSON files into three processed files.

  data/processed/corpus.jsonl     one retrievable element (sentence or table row) per line
  data/processed/pages.jsonl      one full report page per line (for full-page generation later)
  data/processed/questions.jsonl  one question per line, with page_id and gold evidence keys

Run from anywhere:  python scripts/prepare_data.py
"""
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
SPLITS = [("train.json", "train"), ("dev.json", "dev"), ("test.json", "test")]


# ---------------------------------------------------------------- cleaning
def clean_text(text):
    if text is None:
        return ""
    text = str(text)
    # Apostrophes and quotes whose "\u" escape lost its backslash (e.g. "company 2019s")
    text = re.sub(r"(?<!\d)\s*2019(s|t|re|ve|ll|d)\b", r"'\1", text)
    text = re.sub(r"(?<!\d)201[cd]", '"', text)
    return re.sub(r"\s+", " ", text).strip()


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


# ---------------------------------------------------------------- identifiers
def page_id_of(example_id):
    """'ETR/2016/page_23.pdf-2' -> 'ETR/2016/page_23.pdf' (the question number is dropped)."""
    m = re.match(r"^(.*\.pdf)(?:-\d+)?$", example_id)
    return m.group(1) if m else example_id.rsplit("-", 1)[0]


def company_year(pid):
    parts = pid.split("/")
    return parts[0], (parts[1] if len(parts) > 1 else None)


def gold_dict(item):
    gold = (item.get("qa") or {}).get("gold_inds")
    return gold if isinstance(gold, dict) else {}


# ---------------------------------------------------------------- tables
def row_to_sentence(headers, row):
    """Turn one table row into a sentence that keeps its column headers (e.g. the year)."""
    cells = [clean_text(c) for c in row]
    if not any(cells):
        return ""
    parts = [f"Financial metric: {cells[0] or 'unnamed row'}"]
    for i in range(1, len(cells)):
        if cells[i]:
            header = headers[i] if i < len(headers) and headers[i] else f"column {i}"
            parts.append(f"{header}: {cells[i]}")
    return ". ".join(parts) + "."


# ---------------------------------------------------------------- key numbering
def detect_bases(data):
    """FinQA gold keys look like 'text_3' / 'table_2'. Find whether the numbering starts at 0 or 1
    by checking which choice makes the gold text match the sentence / table row it points to."""
    score = {"text": {0: [0, 0], 1: [0, 0]}, "table": {0: [0, 0], 1: [0, 0]}}
    for item in data:
        sents = [clean_text(t) for t in item.get("pre_text", []) + item.get("post_text", [])]
        table = item.get("table", [])
        for key, val in gold_dict(item).items():
            kind, _, num = key.partition("_")
            gold = norm(clean_text(val))
            if kind not in score or not num.isdigit() or len(gold) < 6:
                continue
            for base in (0, 1):
                i = int(num) - base
                ok = False
                if kind == "text" and 0 <= i < len(sents):
                    s = norm(sents[i])
                    ok = len(s) > 5 and (s in gold or gold in s)
                elif kind == "table" and 0 <= i < len(table) and table[i]:
                    label = norm(clean_text(table[i][0]))
                    ok = bool(label) and label in gold
                score[kind][base][1] += 1
                score[kind][base][0] += int(ok)
    bases = {}
    for kind, by_base in score.items():
        rates = {b: (m / t if t else 0.0) for b, (m, t) in by_base.items()}
        bases[kind] = max(rates, key=lambda b: (rates[b], -b))
        print(f"{kind}: numbering base 0 matches {rates[0]:.1%}, base 1 matches {rates[1]:.1%} "
              f"-> using base {bases[kind]}")
        if rates[bases[kind]] < 0.8:
            print(f"  WARNING: only {rates[bases[kind]]:.1%} of '{kind}' gold items align. "
                  "Print a few raw examples and check how gold_inds numbers the evidence.")
    return bases


def build_elements(pid, split, pre, post, table, bases):
    company, year = company_year(pid)
    meta = {"page_id": pid, "split": split, "company": company, "year": year}
    elements = []
    for i, text in enumerate(pre + post):
        if text:
            elements.append((f"text_{i + bases['text']}", "text", text))
    headers = table[0] if table else []
    for j, row in enumerate(table):
        if j == 0:
            cols = [h for h in row if h]
            text = ("Table columns: " + " | ".join(cols)) if cols else ""
        else:
            text = row_to_sentence(headers, row)
        if text:
            elements.append((f"table_{j + bases['table']}", "table", text))
    return [{"id": f"{pid}::{eid}", "text": text,
             "metadata": {**meta, "element_id": eid, "type": kind}} for eid, kind, text in elements]


# ---------------------------------------------------------------- main
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = []
    for filename, split in SPLITS:
        with open(RAW_DIR / filename, "r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            item["_split"] = split
        data.extend(items)
        print(f"{split}: {len(items)} questions")

    bases = detect_bases(data)
    pages, elements, questions, page_ids = {}, [], [], {}
    for item in data:
        split, pid = item["_split"], page_id_of(item.get("id", ""))
        if pid not in pages:
            pre = [clean_text(t) for t in item.get("pre_text", [])]
            post = [clean_text(t) for t in item.get("post_text", [])]
            table = [[clean_text(c) for c in row] for row in item.get("table", [])]
            company, year = company_year(pid)
            pages[pid] = {"page_id": pid, "split": split, "company": company, "year": year,
                          "pre_text": pre, "table": table, "post_text": post}
            els = build_elements(pid, split, pre, post, table, bases)
            elements.extend(els)
            page_ids[pid] = {e["metadata"]["element_id"] for e in els}
        elif pages[pid]["split"] != split:
            print(f"WARNING: page {pid} appears in both {pages[pid]['split']} and {split}")
        qa = item.get("qa") or {}
        gold = gold_dict(item)
        questions.append({
            "id": item.get("id", ""), "page_id": pid, "split": split,
            "question": clean_text(qa.get("question", "")),
            "answer": qa.get("exe_ans"), "answer_text": qa.get("answer"),
            "program": qa.get("program"),
            "gold_keys": list(gold.keys()),
            "gold_texts": {k: clean_text(v) for k, v in gold.items()},
        })

    for name, rows in [("corpus", elements), ("pages", list(pages.values())), ("questions", questions)]:
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = sum(len(q["gold_keys"]) for q in questions)
    found = sum(k in page_ids[q["page_id"]] for q in questions for k in q["gold_keys"])
    print(f"\nQuestions: {len(questions)} | unique pages: {len(pages)} | elements: {len(elements)}")
    print(f"Gold keys that exist as elements on their page: {found}/{total}"
          f" ({found / total:.1%})" if total else "No gold evidence found.")
    print(f"Saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()