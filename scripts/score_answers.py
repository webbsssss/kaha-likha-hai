"""RQ3: answer quality, page citations and "not found" behaviour, from the answers the GPU job wrote.

    python scripts/score_answers.py [answers.jsonl ...]     (default: every results/**/answers.jsonl)

Per pipeline and condition it reports, with 95% bootstrap intervals:
  correct          answerable questions answered correctly (rule-based check, see below)
  cited_ok         answerable questions whose cited page is a gold page
  false_abstain    answerable questions where the system said NOT_FOUND
  abstain_ok       unanswerable questions where the system said NOT_FOUND
  silent_error     questions answered wrongly without any flag (wrong answer, or an answer to an unanswerable one)

Correctness rules (no LLM judge, so anyone can re-run them):
  insurance set   every pattern in the question's answer_keys must match the reply; "NEG" means the reply must
                  say no / not / excluded
  MMLongBench     Int: same integer; Str: normalised gold text inside the reply, or token F1 >= 0.6;
                  List: every item inside the reply. (The official protocol uses a GPT-4o extractor; ours is stricter
                  on wording and looser on format, so numbers are not directly comparable with the leaderboard.)
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kaha.metrics import fmt, mean_ci  # noqa: E402

ABSTAIN = re.compile(r"not[_ ]found|not (stated|mentioned|specified|provided|available|given|present|found)|"
                     r"does not (state|mention|specify|contain|provide|say)|do not (state|mention|contain)|"
                     r"no information|i don.t know|cannot be determined|unable to (find|determine)|"
                     r"isn.t (mentioned|stated)", re.I)
NEG = re.compile(r"\b(no|not|excluded|exclusion|cannot|can.t|isn.t|aren.t|doesn.t|won.t)\b", re.I)
NUM_WORDS = {"fifteen": "15", "thirty": "30", "sixty": "60", "ninety": "90", "twenty four": "24", "thirty six": "36"}


def parse_reply(reply: str) -> dict:
    """Patram replies with JSON, sometimes inside a code fence. Fall back to the raw text."""
    text = re.sub(r"^```(json)?|```$", "", reply.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        a = re.search(r'"answer"\s*:\s*"([^"]*)"', text)
        if a:
            page = re.search(r'"(image|page)"\s*:\s*(\d+)', text)
            return {"answer": a.group(1), **({page.group(1): int(page.group(2))} if page else {})}
    return {"answer": text}


def abstained(parsed: dict) -> bool:
    ans = str(parsed.get("answer", "")).strip()
    return not ans or ans.upper() == "NOT_FOUND" or bool(ABSTAIN.search(ans) and len(ans) < 160)


def norm(s: str) -> str:
    s = s.lower().replace("\u20b9", "rs ")
    for w, d in NUM_WORDS.items():
        s = s.replace(w, d)
    return s


def insurance_correct(q: dict, parsed: dict, strict: bool = False) -> bool:
    """Every answer key must match. By default the answer and the quote shown next to it are read together (what the
    user sees); strict=True reads the answer text alone."""
    fields = ("answer",) if strict else ("answer", "quote")
    ans = norm(" ".join(str(parsed.get(k, "")) for k in fields))
    for key in q["answer_keys"]:
        if key == "NEG":
            if not NEG.search(ans):
                return False
        elif not re.search(key, ans, re.I):
            return False
    return True


def _clean(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split().__str__()


def _tokens(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def mmlb_correct(q: dict, parsed: dict) -> bool:
    ans = str(parsed.get("answer", ""))
    gold = q["answer"]
    fmt_ = q["answer_format"]
    if fmt_ == "Int":
        nums = re.findall(r"-?\d+", ans.replace(",", ""))
        return bool(nums) and int(nums[0]) == int(float(gold))
    if fmt_ == "List":
        try:
            items = ast.literal_eval(gold)
        except (ValueError, SyntaxError):
            items = [gold]
        a = " ".join(_tokens(ans))
        if not all(" ".join(_tokens(str(it))) in a for it in items):
            return False
        # A reply that lists far more items than asked for is not a correct answer (e.g. every exhibit P-5..P-26).
        n_reply = len([x for x in re.split(r",|;|\band\b|\n", ans) if x.strip()])
        return n_reply <= len(items) + 1
    g, a = _tokens(gold), _tokens(ans)
    if " ".join(g) in " ".join(a):
        return True
    common = sum(min(g.count(t), a.count(t)) for t in set(g))
    if not common:
        return False
    p, r = common / len(a), common / len(g)
    return 2 * p * r / (p + r) >= 0.6


def cited_page(rec: dict, parsed: dict) -> str | None:
    n = parsed.get("image", parsed.get("page"))
    try:
        n = int(n)
    except (TypeError, ValueError):
        return None
    return rec["top_pages"][n - 1] if 1 <= n <= len(rec["top_pages"]) else None


def main() -> None:
    files = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "results").glob("**/answers.jsonl"))
    qs = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8"))}
    mq = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "mmlb" / "questions.jsonl", encoding="utf-8"))}
    recs = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs.setdefault(r["job"], r)
    # Real phone photos cover only some pages: score a question there only if all its evidence pages were photographed.
    real_f = ROOT / "data" / "real_photos" / "pages.jsonl"
    real_pages = {json.loads(line)["page_id"] for line in open(real_f, encoding="utf-8")} if real_f.exists() else set()
    for job in [j for j in recs if j.split("|")[2] == "real"]:
        q = qs.get(job.split("|")[0])
        if q is None or (q["answerable"] and not set(q["gold_pages"]) <= real_pages):
            del recs[job]
    groups = defaultdict(lambda: defaultdict(list))
    detail = []
    for job, r in recs.items():
        qid, pipe, cond, lang = job.split("|")
        q = qs.get(qid) or mq.get(qid)
        is_mmlb = qid in mq
        parsed = parse_reply(r["reply"])
        abst = abstained(parsed)
        gold = set(q["gold_pages"])
        g = groups[(("MMLongBench" if is_mmlb else "insurance"), pipe, cond, lang)]
        if q["answerable"]:
            ok = (not abst) and (mmlb_correct(q, parsed) if is_mmlb else insurance_correct(q, parsed))
            ok_strict = (not abst) and (mmlb_correct(q, parsed) if is_mmlb else insurance_correct(q, parsed, True))
            cp = cited_page(r, parsed)
            g["correct"].append(float(ok))
            g["correct_strict"].append(float(ok_strict))
            g["cited_ok"].append(float(bool(cp and cp in gold)))
            g["retrieved_gold"].append(float(bool(gold & set(r["top_pages"]))))
            g["false_abstain"].append(float(abst))
            g["silent_error"].append(float((not abst) and not ok))
        else:
            ok = abst
            g["abstain_ok"].append(float(abst))
            g["silent_error"].append(float(not abst))
        g["seconds"].append(r["seconds"])
        detail.append({"job": job, "answerable": q["answerable"], "correct": ok, "abstained": abst,
                       "answer": parsed.get("answer"), "cited": cited_page(r, parsed), "gold": sorted(gold),
                       "top_pages": r["top_pages"]})
    print(f"{len(recs)} answers from {len(files)} file(s)\n")
    hdr = f"{'set':12} {'pipe':4} {'cond':6} {'lang':6} {'n':>3}  {'correct':>18} {'cited_ok':>18} " \
          f"{'false_abst':>18} {'abstain_ok':>18} {'silent_err':>18} {'s/ans':>6}"
    print(hdr)
    table = {}
    for key in sorted(groups):
        g = groups[key]
        row = {m: mean_ci(v) for m, v in g.items() if m != "seconds"}
        row["seconds"] = sum(g["seconds"]) / len(g["seconds"])
        row["n"] = len(g["seconds"])
        table["|".join(key)] = row
        cells = " ".join(f"{fmt(row[m]) if m in row else '-':>18}" for m in
                         ("correct", "cited_ok", "false_abstain", "abstain_ok", "silent_error"))
        print(f"{key[0]:12} {key[1]:4} {key[2]:6} {key[3]:6} {row['n']:>3}  {cells} {row['seconds']:6.1f}")
    out = ROOT / "results" / "answers_scored.json"
    # Paired differences on the same questions (a minus b), 95% bootstrap interval.
    from kaha.metrics import paired_diff_ci

    per = defaultdict(dict)
    for d in detail:
        qid, pipe, cond, lang = d["job"].split("|")
        per[f"{pipe}|{cond}|{lang}"][qid] = d
    pairs = [("F1|photo|en", "F2|photo|en", "photo, same pages: image vs OCR text"),
             ("P1|photo|en", "P2|photo|en", "photo, each with its own search: image vs OCR text"),
             ("P1|clean|en", "P3|clean|en", "clean PDF: image vs PDF text layer"),
             ("P1|clean|en", "P2|clean|en", "clean PDF: image vs OCR text"),
             ("F1|photo|hi2en", "F1|photo|en", "photo: Hindi (translated) vs English question"),
             ("P1|photo|hi2en", "P1|photo|en", "photo, card search: Hindi (translated) vs English"),
             ("P1|mmlb|en", "P3|mmlb|en", "MMLongBench-Doc: image vs PDF text layer"),
             ("F1|real|en", "F2|real|en", "real photos, same pages: image vs OCR text"),
             ("F1|real|hi2en", "F1|real|en", "real photos: Hindi (translated) vs English question"),
             ("F1|real|en", "F1|photo|en", "same questions: real photo vs simulated photo")]
    allq = {**qs, **mq}
    paired = {}
    print("\nPaired differences, same questions (a - b), 95% bootstrap interval, in points:")
    for a_key, b_key, name in pairs:
        A, B = per.get(a_key, {}), per.get(b_key, {})
        common = sorted(set(A) & set(B))
        if not common:
            continue
        res = {}
        for metric, sel in (("correct", lambda q: allq[q]["answerable"]), ("silent_error", lambda q: True)):
            ids = [q for q in common if q in allq and sel(q)]
            if metric == "correct":
                va = [float(A[q]["correct"]) for q in ids]
                vb = [float(B[q]["correct"]) for q in ids]
            else:
                va = [float((not A[q]["abstained"]) and not A[q]["correct"]) if allq[q]["answerable"]
                      else float(not A[q]["abstained"]) for q in ids]
                vb = [float((not B[q]["abstained"]) and not B[q]["correct"]) if allq[q]["answerable"]
                      else float(not B[q]["abstained"]) for q in ids]
            res[metric] = {"n": len(ids), "diff": paired_diff_ci(va, vb)}
        paired[name] = res
        print(f"  {name:55} correct {fmt(res['correct']['diff']):>22} (n={res['correct']['n']})   "
              f"silent errors {fmt(res['silent_error']['diff']):>22}")
    out.write_text(json.dumps({"table": table, "paired": paired, "detail": detail}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
