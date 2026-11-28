"""Grade a predictions file: accuracy with confidence intervals, abstention, citations, closed-book priors.

Run:  python scripts/evaluate_answers.py --pred predictions_r0_test_Qwen2.5-7B-Instruct.jsonl
For a closed-book run made with --samples 5, the summary also counts "stable correct" questions:
the questions the model answers correctly in at least --stable of its samples (Gate 0 of the plan).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from answer_utils import grade

BASE_DIR = Path(__file__).resolve().parent.parent
PROC = BASE_DIR / "data" / "processed"


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def n_steps(program):
    return len(re.findall(r"[a-z_]+\(", program or ""))


def cited_ids(raw):
    found = re.findall(r"sources?\s*:\s*(.+)", raw or "", flags=re.I)
    return set(re.findall(r"(?:text|table)_\d+", found[-1])) if found else set()


def cluster_ci(values, clusters, n_boot=1000, seed=0):
    """95% interval of the mean, resampling whole report pages (questions on a page are not independent)."""
    pages = sorted(set(clusters))
    where = {p: i for i, p in enumerate(pages)}
    total, count = np.zeros(len(pages)), np.zeros(len(pages))
    for v, c in zip(values, clusters):
        total[where[c]] += v
        count[where[c]] += 1
    rng = np.random.default_rng(seed)
    means = [total[pick].sum() / count[pick].sum()
             for pick in (rng.integers(0, len(pages), len(pages)) for _ in range(n_boot))]
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="file name inside data/processed, or a full path")
    ap.add_argument("--stable", type=float, default=0.8, help="share of samples that must be correct")
    args = ap.parse_args()
    path = Path(args.pred) if Path(args.pred).exists() else PROC / args.pred

    questions = {q["id"]: q for q in read_jsonl(PROC / "questions.jsonl")}
    rows = []
    for p in read_jsonl(path):
        q = questions[p["id"]]
        raws = p.get("raws") or [p["raw"]]
        graded = [grade(r, q.get("answer_text"), q.get("answer")) for r in raws]
        gold = set(q["gold_keys"])
        keys = {t.split("_")[0] for t in gold}
        steps = n_steps(q.get("program"))
        row = {"id": p["id"], "page_id": p["page_id"], "samples": len(raws),
               "type": "+".join(sorted(keys)) or "none", "steps": "3+" if steps >= 3 else str(steps),
               "strict": float(np.mean([g["strict"] for g in graded])),
               "lenient": float(np.mean([g["lenient"] for g in graded])),
               "parsed": float(np.mean([g["parsed"] for g in graded])),
               "abstained": float(np.mean([g["abstained"] for g in graded])), "final": graded[0]["final"]}
        if "raw" in p:
            cited = cited_ids(p["raw"])
            row["cited"] = bool(cited)
            if cited and gold:
                row["cite_precision"] = len(cited & gold) / len(cited)
                row["cite_recall"] = len(cited & gold) / len(gold)
        rows.append(row)

    n = len(rows)
    clusters = [r["page_id"] for r in rows]
    print(f"{path.name}: {n} questions")
    print(f"parsed {np.mean([r['parsed'] for r in rows]):.1%} | abstained {np.mean([r['abstained'] for r in rows]):.1%}")
    for key in ("strict", "lenient"):
        vals = [r[key] for r in rows]
        lo, hi = cluster_ci(vals, clusters)
        print(f"accuracy ({key}): {np.mean(vals):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    cited_rows = [r for r in rows if "cited" in r]
    if cited_rows:
        with_prec = [r for r in cited_rows if "cite_precision" in r]
        print(f"answers with a Sources line: {np.mean([r['cited'] for r in cited_rows]):.1%}"
              + (f" | citation precision {np.mean([r['cite_precision'] for r in with_prec]):.3f}, "
                 f"recall {np.mean([r['cite_recall'] for r in with_prec]):.3f}" if with_prec else ""))
    for field in ("type", "steps"):
        print(f"\nstrict accuracy by {field}")
        for g in sorted({r[field] for r in rows}):
            sub = [r["strict"] for r in rows if r[field] == g]
            print(f"  {g:<12}{np.mean(sub):.3f}  (n={len(sub)})")
    if any(r["samples"] > 1 for r in rows):
        stable = [r for r in rows if r["strict"] >= args.stable]
        print(f"\nClosed-book: mean per-sample accuracy {np.mean([r['strict'] for r in rows]):.3f}; "
              f"stable-correct questions (>= {args.stable:.0%} of samples correct): {len(stable)} of {n}")

    out = PROC / f"graded_{path.stem}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()