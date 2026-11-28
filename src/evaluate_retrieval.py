"""Retrieval evaluation on FinQA with element-level gold evidence.

R1 = retrieve within the question's own report page (the setting the FinQA paper uses).
R2 = retrieve over the whole indexed corpus. FinQA questions rarely name the company, so R2
     with the original wording is expected to score low; it is reported for completeness.

A retrieved element is relevant only if its page_id matches the question's page AND its
element_id is one of the gold keys (e.g. 'text_3', 'table_2'). No text matching is used.

Run:  python scripts/evaluate_retrieval.py --split test --setting both
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
PROC = BASE_DIR / "data" / "processed"
VECTOR_STORE_PATH = BASE_DIR / "data" / "vector_store"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
KS = (1, 3, 5)
POOL_DEPTH = 50


def load_questions(split):
    questions = []
    with open(PROC / "questions.jsonl", "r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item.get("split") == split and item.get("gold_keys"):
                questions.append(item)
    print(f"Loaded {len(questions)} {split} questions with gold evidence")
    return questions


def load_store():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME, encode_kwargs={"batch_size": 64, "normalize_embeddings": True})
    store = FAISS.load_local(str(VECTOR_STORE_PATH), embeddings, allow_dangerous_deserialization=True)
    n = store.index.ntotal
    vecs = store.index.reconstruct_n(0, n).astype("float32")      # reuse stored vectors
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    docs = [store.docstore.search(store.index_to_docstore_id[i]) for i in range(n)]
    meta = [(d.metadata["page_id"], d.metadata["element_id"]) for d in docs]
    texts = [d.page_content for d in docs]
    print(f"Loaded {n} indexed elements")
    return embeddings, vecs, meta, texts


def score_ranking(ranked, page_id, gold):
    """ranked: list of (page_id, element_id) from best to worst."""
    flags = [(p == page_id and e in gold) for p, e in ranked]
    out = {}
    for k in KS:
        found = {e for (p, e), f in zip(ranked[:k], flags[:k]) if f}
        out[f"hit@{k}"] = float(bool(found))                  # any gold element in top k
        out[f"recall@{k}"] = len(found) / len(gold)           # share of gold elements found
        out[f"all@{k}"] = float(len(found) == len(gold))      # every gold element found
    out["mrr"] = next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
    return out, flags


def gold_type(gold):
    return "+".join(sorted({k.split("_")[0] for k in gold}))


def evaluate(setting, questions, qvecs, vecs, meta, page_rows, page_elems):
    results, skipped = [], 0
    for qi, item in enumerate(questions):
        pid = item["page_id"]
        gold = set(item["gold_keys"]) & page_elems.get(pid, set())
        if not gold:                         # gold key not found among this page's elements
            skipped += 1
            continue
        if setting == "r1":
            rows = page_rows[pid]
            order = np.argsort(-(vecs[rows] @ qvecs[qi]))
            ranked_rows = [rows[i] for i in order]
        else:
            scores = vecs @ qvecs[qi]
            top = np.argpartition(-scores, POOL_DEPTH)[:POOL_DEPTH]
            ranked_rows = list(top[np.argsort(-scores[top])])
        ranked = [meta[r] for r in ranked_rows]
        metrics, flags = score_ranking(ranked, pid, gold)
        if setting == "r2":                  # page-level hit: did we land on the right page at all?
            for k in KS:
                metrics[f"page_hit@{k}"] = float(any(p == pid for p, _ in ranked[:k]))
        results.append({"id": item["id"], "page_id": pid, "gold": sorted(gold),
                        "type": gold_type(gold), "top5": [e for _, e in ranked[:5]],
                        "top5_pages_ok": [p == pid for p, _ in ranked[:5]], "metrics": metrics,
                        "rows": ranked_rows[:3]})
    return results, skipped


def summarize(setting, results, skipped):
    print("\n" + "=" * 60)
    print(f"{setting.upper()}  evaluated {len(results)} questions (skipped {skipped}: gold not on page)")
    groups = {"all": results}
    for r in results:
        groups.setdefault(r["type"], []).append(r)
    names = list(results[0]["metrics"]) if results else []
    print(f"{'group':<14}{'n':>6}  " + "  ".join(f"{m:>9}" for m in names))
    for g, rs in groups.items():
        vals = [np.mean([r["metrics"][m] for r in rs]) for m in names]
        print(f"{g:<14}{len(rs):>6}  " + "  ".join(f"{v:>9.4f}" for v in vals))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--setting", default="both", choices=["r1", "r2", "both"])
    args = parser.parse_args()

    questions = load_questions(args.split)
    embeddings, vecs, meta, texts = load_store()
    qvecs = np.array(embeddings.embed_documents([q["question"] for q in questions]), dtype="float32")
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-12

    page_rows, page_elems = defaultdict(list), defaultdict(set)
    for row, (pid, eid) in enumerate(meta):
        page_rows[pid].append(row)
        page_elems[pid].add(eid)

    for setting in (["r1", "r2"] if args.setting == "both" else [args.setting]):
        results, skipped = evaluate(setting, questions, qvecs, vecs, meta, page_rows, page_elems)
        if not results:
            print(f"{setting}: nothing to evaluate")
            continue
        summarize(setting, results, skipped)
        out = PROC / f"retrieval_results_{setting}_{args.split}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump([{k: v for k, v in r.items() if k != "rows"} for r in results], f, indent=1)
        print(f"Saved {out}")
        misses = [r for r in results if r["metrics"]["hit@5"] == 0][:2]
        for r in misses:
            q = next(x for x in questions if x["id"] == r["id"])
            print(f"\nMISS  {q['question']}\n  gold: {r['gold']}\n  top retrieved: "
                  f"{[texts[i][:90] for i in r['rows'][:2]]}")
    print("\nReference: the FinQA paper reports 89.66% / 93.63% recall at top 3 / 5 for a BERT retriever "
          "within a page. Check the paper's exact recall definition before comparing.")


if __name__ == "__main__":
    main()