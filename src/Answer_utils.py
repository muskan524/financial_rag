"""Answer extraction and numeric grading for FinQA-style questions.

Strict grading requires the unit marker to agree (a % answer must match a % gold answer).
Lenient grading ignores % and scale words ("million"), so a bare 14.1 matches gold "14.1%".
Neither mode converts between a ratio (0.141) and a percentage (14.1).
"""
import re

NUMBER = re.compile(r"\(?\s*[-−–]?\s*\$?\s*[-−–]?\s*\(?\d[\d,]*(?:\.\d+)?\)?")
SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def extract_final(raw):
    """Text after the last 'Answer:' marker, else the last non-empty line."""
    found = re.findall(r"answer\s*:\s*(.+)", raw or "", flags=re.I)
    if found:
        return found[-1].strip()
    lines = [line for line in (raw or "").strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def parse_answer(text):
    """Return a dict describing the answer, or None if no answer can be read."""
    t = str(text).strip()
    low = t.lower()
    if low.startswith("insufficient"):
        return {"kind": "abstain"}
    m = re.match(r"^(yes|no)\b", low)
    if m:
        return {"kind": "bool", "value": m.group(1)}
    m = NUMBER.search(t)
    if not m:
        return None
    token = m.group(0)
    digits = re.sub(r"[^\d.]", "", token)
    if not digits or digits == ".":
        return None
    value = float(digits)
    if re.search(r"[-−–]", token) or ("(" in token and ")" in token):   # minus sign or accounting (1,234)
        value = -value
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    scale = next((v for w, v in SCALES.items() if re.search(rf"\b{w}\b", low)), 1.0)
    return {"kind": "num", "value": value, "decimals": decimals,
            "percent": "%" in t or "percent" in low, "scale": scale}


def _close(p, dp, gs, dg, gexact):
    """Equal after rounding to the coarser precision, unless rounding would erase the number."""
    if gs == 0 and p == 0:
        return True
    d = min(dp, dg)
    if abs(gexact) < 10 ** (-d):
        return False
    return abs(round(p, d) - round(gs, d)) < 1e-9 or abs(round(p, dp) - round(gexact, dp)) < 1e-9


def grade(raw, gold_text, exe_ans):
    """Grade one raw model output against the gold answer string and executed answer."""
    final = extract_final(raw)
    pred = parse_answer(final)
    out = {"final": final, "parsed": pred is not None, "abstained": bool(pred and pred["kind"] == "abstain"),
           "strict": False, "lenient": False}
    if pred is None or pred["kind"] == "abstain":
        return out
    # yes/no questions
    gold_bool = next((str(x).lower() for x in (exe_ans, gold_text) if str(x).lower() in ("yes", "no")), None)
    if gold_bool:
        ok = pred["kind"] == "bool" and pred["value"] == gold_bool
        out["strict"] = out["lenient"] = ok
        return out
    gold = parse_answer(gold_text) if gold_text not in (None, "") else None
    if pred["kind"] != "num" or not gold or gold["kind"] != "num":
        return out
    gs, dg = gold["value"], gold["decimals"]
    gexact = gs
    if isinstance(exe_ans, (int, float)):         # choose the exact value that matches the gold string's unit
        gexact = min((exe_ans, exe_ans * 100), key=lambda c: abs(c - gs))
    out["lenient"] = _close(pred["value"], pred["decimals"], gs, dg, gexact)
    out["strict"] = (pred["percent"] == gold["percent"]
                     and _close(pred["value"] * pred["scale"], pred["decimals"], gs, dg, gexact))
    return out