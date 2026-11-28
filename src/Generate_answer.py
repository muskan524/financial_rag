"""Generate answers with an open-weight LLM. Greedy decoding by default (deterministic).

Modes
  r0      the whole report page is the context (isolates generation from retrieval)
  r1      only the top-k retrieved elements from the question's own page are the context
  closed  no document: the model sees only the company ticker, year and question.
          Use --samples 5 to probe what the model already "knows" (Gate 0 of the plan).
          FinQA questions rarely name the company, so without this prefix a closed-book
          test would score near zero and wrongly suggest the model has no priors.

Examples
  python scripts/generate_answers.py --mode r0 --split test --limit 50
  python scripts/generate_answers.py --mode closed --split dev --samples 5 --limit 200
Results are appended to data/processed/predictions_<mode>_<split>_<model>.jsonl and the run resumes
if interrupted.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROC = BASE_DIR / "data" / "processed"

SYSTEM = "You are a careful financial analyst answering questions about a company's annual report."
FORMAT = ("finish with exactly two lines:\nAnswer: <final number, or yes/no; add % for percentages; "
          "no units or words>\nSources: <ids of the elements you used, for example [text_2][table_3]>\n"
          "If the information is not sufficient, write 'Answer: INSUFFICIENT'.")
USER_CONTEXT = ("Use only the report content below. Each element has an id.\n\n{context}\n\n"
                "Question: {question}\n\nThink step by step briefly, then " + FORMAT)
USER_CLOSED = ("Company ticker: {company}. Annual report year: {year}.\n\nQuestion: {question}\n\n"
               "Answer from your own knowledge only and give your best answer even if unsure. "
               "Finish with one line:\nAnswer: <final number, or yes/no; add % for percentages; no units or words>")


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def infer_bases(corpus):
    """Smallest element number seen per type = the numbering base used by prepare_data.py."""
    lows = {"text": None, "table": None}
    for row in corpus:
        kind, _, num = row["metadata"]["element_id"].partition("_")
        if kind in lows and num.isdigit():
            lows[kind] = int(num) if lows[kind] is None else min(lows[kind], int(num))
    return {k: (v if v is not None else 0) for k, v in lows.items()}


def format_page(page, bases):
    """Whole page with element ids, in reading order: text before, table, text after."""
    lines, i = [], 0
    for sentence in page["pre_text"]:
        if sentence:
            lines.append(f"[text_{bases['text'] + i}] {sentence}")
        i += 1
    lines.append("Table:")
    for j, row in enumerate(page["table"]):
        if any(row):
            lines.append(f"[table_{bases['table'] + j}] " + " | ".join(row))
    for sentence in page["post_text"]:
        if sentence:
            lines.append(f"[text_{bases['text'] + i}] {sentence}")
        i += 1
    return "\n".join(lines)


def retrieve_r1(questions, k):
    """Top-k elements within each question's own page, ranked by embedding similarity."""
    import numpy as np
    from evaluate_retrieval import load_store

    embeddings, vecs, meta, texts = load_store()
    rows_by_page = defaultdict(list)
    for r, (pid, _) in enumerate(meta):
        rows_by_page[pid].append(r)
    qvecs = np.array(embeddings.embed_documents([q["question"] for q in questions]), dtype="float32")
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-12
    contexts, ids = {}, {}
    for qi, q in enumerate(questions):
        rows = rows_by_page.get(q["page_id"], [])
        order = np.argsort(-(vecs[rows] @ qvecs[qi]))[:k]
        chosen = [rows[i] for i in order]
        contexts[q["id"]] = "\n".join(f"[{meta[r][1]}] {texts[r]}" for r in chosen)
        ids[q["id"]] = [meta[r][1] for r in chosen]
    return contexts, ids


def build_prompt(mode, question, page, bases, retrieved_context=None):
    if mode == "closed":
        company, _, rest = page["page_id"].partition("/")
        return USER_CLOSED.format(company=company, year=rest.split("/")[0], question=question)
    context = retrieved_context if mode == "r1" else format_page(page, bases)
    return USER_CONTEXT.format(context=context, question=question)


def load_model(name, load_4bit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto"}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return tok, model


def generate(tok, model, prompts, max_new_tokens, samples, temperature):
    import torch

    chats = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
    enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
    kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id}
    if samples > 1:
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.95, num_return_sequences=samples)
    else:
        kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **kwargs)
    decoded = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [decoded[i * samples:(i + 1) * samples] for i in range(len(prompts))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["r0", "r1", "closed"], default="r0")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--limit", type=int, default=0, help="0 = all questions")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--k", type=int, default=5, help="elements kept in r1 mode")
    ap.add_argument("--samples", type=int, default=1, help=">1 turns on sampling (closed-book probe)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--load_4bit", action="store_true", help="needs bitsandbytes; for small GPUs")
    args = ap.parse_args()

    questions = [q for q in read_jsonl(PROC / "questions.jsonl") if q["split"] == args.split]
    if args.limit:
        questions = questions[:args.limit]
    pages = {p["page_id"]: p for p in read_jsonl(PROC / "pages.jsonl")}
    bases = infer_bases(read_jsonl(PROC / "corpus.jsonl"))
    contexts, retrieved = (retrieve_r1(questions, args.k) if args.mode == "r1" else ({}, {}))

    out_path = PROC / f"predictions_{args.mode}_{args.split}_{args.model.split('/')[-1]}.jsonl"
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [q for q in questions if q["id"] not in done]
    print(f"{len(questions)} questions, {len(done)} already done, {len(todo)} to run -> {out_path.name}")
    if not todo:
        return
    tok, model = load_model(args.model, args.load_4bit)

    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            prompts = [build_prompt(args.mode, q["question"], pages[q["page_id"]], bases, contexts.get(q["id"]))
                       for q in batch]
            outputs = generate(tok, model, prompts, args.max_new_tokens, args.samples, args.temperature)
            for q, outs in zip(batch, outputs):
                record = {"id": q["id"], "page_id": q["page_id"], "mode": args.mode, "model": args.model}
                record["raws" if args.samples > 1 else "raw"] = outs if args.samples > 1 else outs[0]
                if args.mode == "r1":
                    record["retrieved_ids"] = retrieved[q["id"]]
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(i + args.batch_size, len(todo))}/{len(todo)}")


if __name__ == "__main__":
    main()