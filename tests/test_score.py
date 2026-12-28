import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from score_answers import abstained, insurance_correct, mmlb_correct, parse_reply  # noqa: E402

QS = {q["qid"]: q for q in map(json.loads, open(ROOT / "data" / "questions" / "questions.jsonl", encoding="utf-8"))}


def check(qid, reply):
    p = parse_reply(reply)
    return (not abstained(p)) and insurance_correct(QS[qid], p)


def test_limits_need_every_number():
    assert check("AS01", '{"answer": "2% of sum insured, maximum Rs.5000 per day", "image": 1}')
    assert not check("AS01", '{"answer": "Rs. 5,000 per day"}')


def test_negative_answers():
    assert check("AS11", '{"answer": "Maternity expenses are excluded", "image": 2}')
    assert not check("AS11", '{"answer": "Yes, delivery is covered"}')


def test_code_fenced_json():
    assert check("SF06", '```json\n{"answer": "Rs. 750 per hospitalization, Rs. 1,500 per policy period", "image": 1}\n```')


def test_abstention_forms():
    assert abstained(parse_reply('{"answer": "NOT_FOUND"}'))
    assert abstained(parse_reply("The pages do not state the premium."))
    assert not abstained(parse_reply('{"answer": "36 months of continuous coverage"}'))


def test_mmlb_rules():
    assert mmlb_correct({"answer": "3", "answer_format": "Int"}, {"answer": "There are 3 charts"})
    assert mmlb_correct({"answer": "['White', '10%']", "answer_format": "List"}, {"answer": "White, 10%"})
    assert mmlb_correct({"answer": "Capt. John W. Sanders", "answer_format": "Str"},
                        {"answer": "Captain John W. Sanders"})
    assert not mmlb_correct({"answer": "Europe", "answer_format": "Str"}, {"answer": "Asia"})
