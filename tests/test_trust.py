import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kaha.trust import verify  # noqa: E402

PAGE = ("1.3. Cataract Treatment The Company shall indemnify medical expenses incurred for treatment of Cataract, "
        "subject to a limit of 25% of Sum Insured or Rs.40,000/-, whichever is lower, per each eye in one policy year.")


def test_digital_page_verified():
    r = verify("25% of Sum Insured or Rs.40,000/-", "subject to a limit of 25% of Sum Insured or Rs.40,000/-", PAGE, True)
    assert r["verified"]


def test_digital_page_wrong_number_flagged():
    assert not verify("Rs.50,000 per eye", "subject to a limit of 25% of Sum Insured or Rs.40,000/-", PAGE, True)["verified"]


def test_digital_page_invented_quote_flagged():
    assert not verify("25%", "Cataract is covered without any limit", PAGE, True)["verified"]


def test_photo_ocr_run_together_still_matches_numbers():
    ocr = "1.3.CataractTreatment TheCompanyshall indemnify...25%ofSumInsuredorRs.40,000/-,whicheverislower"
    assert verify("Rs.40,000 per eye", "", ocr, False)["verified"]
    assert not verify("Rs.45,000 per eye", "", ocr, False)["verified"]
