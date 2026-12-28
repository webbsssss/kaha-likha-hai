"""Print, for each document, which pages mention each topic (hit counts), to guide gold labelling.

    python scripts/topic_map.py [doc_id ...]
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOPICS = {
    "initial_wait": r"first 30 days|30 days (from|of) the (first )?policy|initial waiting",
    "ped": r"pre-?existing disease",
    "specific_wait": r"specified disease|specific (disease|illness)|24 months|two years",
    "maternity": r"maternity|childbirth|new ?born",
    "room_rent": r"room rent|room category|single private",
    "icu": r"\bICU\b|intensive care",
    "pre_hosp": r"pre-?hospitali[sz]ation",
    "post_hosp": r"post-?hospitali[sz]ation",
    "ambulance": r"ambulance",
    "ayush": r"\bAYUSH\b",
    "cataract": r"cataract",
    "modern": r"robotic|stem cell|modern treatment|bronchial thermoplasty",
    "copay": r"co-?pay",
    "bonus": r"cumulative bonus|no claim bonus|loyalty|carry forward",
    "restore": r"restor|recharge|reinstat|reassure",
    "free_look": r"free look",
    "grace": r"grace period",
    "intimation": r"intimat|notif\w+ of claim",
    "domiciliary": r"domiciliary|home care|home treatment",
    "organ": r"organ donor",
    "bariatric": r"bariatric|obesity|morbid",
    "refractive": r"refractive|dioptre|diopter",
    "moratorium": r"moratorium|sixty months|60 months",
    "portability": r"portab|migration",
    "checkup": r"health check|check-?up",
    "dental": r"dental",
    "cosmetic": r"cosmetic|plastic surgery",
    "abroad": r"outside india|abroad|overseas|global",
    "deductible": r"deductible",
    "opd": r"\bOPD\b|out-?patient",
}


def main() -> None:
    wanted = set(sys.argv[1:])
    hits = defaultdict(lambda: defaultdict(dict))
    for line in open(ROOT / "data" / "pages.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if wanted and p["doc_id"] not in wanted:
            continue
        text = p["text_layer"]
        for t, rx in TOPICS.items():
            n = len(re.findall(rx, text, re.IGNORECASE))
            if n:
                hits[p["doc_id"]][t][p["page"]] = n
    for doc, topics in hits.items():
        print(f"== {doc}")
        for t in TOPICS:
            if t in topics:
                pages = " ".join(f"{pg}({n})" if n > 1 else str(pg) for pg, n in sorted(topics[t].items()))
                print(f"  {t:13} {pages}")


if __name__ == "__main__":
    main()
