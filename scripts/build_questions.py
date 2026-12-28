"""Build the policyholder question set: data/questions/questions.jsonl

    python scripts/build_questions.py          # validate and write
    python scripts/build_questions.py --show   # also print every gold page snippet for review

How the labels are made. Each question carries one or more `evidence` patterns. A page is a gold page when its
PDF text layer matches one of them, so the labels are reproducible and anyone can audit them. The script fails if
a pattern matches nothing. Unanswerable questions (answerable=False) ask for something the document does not state.

Provenance: questions, Hindi wording and answers come from the policy text and must be
checked by the team (field `checked_by`). Hindi is written the way people type it, with common English insurance
words kept (claim, room rent, waiting period).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRODUCTS = {
    "hdfc_arogya_sanjeevani_pw": "HDFC ERGO Arogya Sanjeevani",
    "hdfc_optima_secure_pw": "HDFC ERGO my:Optima Secure",
    "hdfc_optima_secure_cis": "HDFC ERGO my:Optima Secure",
    "star_family_health_optima_pw": "Star Health Family Health Optima",
    "niva_reassure2_pw": "Niva Bupa ReAssure 2.0",
    "care_supreme_pw": "Care Supreme",
    "tata_medicare_pw": "Tata AIG MediCare",
}
OPTIMA = ["hdfc_optima_secure_pw", "hdfc_optima_secure_cis"]

# (qid, docs, question_en, question_hi, answer or None if unanswerable, [evidence regex], kind)
Q = [
    # ---------------- HDFC ERGO Arogya Sanjeevani
    ("AS01", ["hdfc_arogya_sanjeevani_pw"], "What is the room rent limit per day?",
     "रूम रेंट की प्रतिदिन सीमा कितनी है?",
     "Room, boarding and nursing together: 2% of the sum insured, up to Rs 5,000 per day.",
     [r"Room Rent, Boarding, Nursing Expenses.{0,90}2% of the sum insured"], "limit"),
    ("AS02", ["hdfc_arogya_sanjeevani_pw"], "How much is paid per day for ICU charges?",
     "ICU के लिए प्रतिदिन कितना पैसा मिलेगा?",
     "5% of the sum insured, up to Rs 10,000 per day.",
     [r"5% of the sum insured subject to maximum of Rs\.?\s?10,000",
      r"Intensive Care Unit \(ICU\) / Intensive Cardiac Care Unit \(ICCU\) expenses up to 5% of sum insured"], "limit"),
    ("AS03", ["hdfc_arogya_sanjeevani_pw"], "How much is covered for cataract surgery?",
     "मोतियाबिंद (cataract) के ऑपरेशन के लिए कितना कवर मिलता है?",
     "25% of the sum insured or Rs 40,000, whichever is lower, per eye in a policy year.",
     [r"Cataract.{0,90}25% of Sum Insured or Rs\.?\s?40,000"], "limit"),
    ("AS04", ["hdfc_arogya_sanjeevani_pw"], "Is there a waiting period before I can claim for cataract treatment?",
     "मोतियाबिंद के इलाज का क्लेम करने से पहले कोई waiting period है?",
     "Yes. Cataract is in the list of conditions with a 24-month waiting period.",
     [r"24 Months waiting period.{0,700}Cataract"], "waiting"),
    ("AS05", ["hdfc_arogya_sanjeevani_pw"], "For how many days before admission are medical expenses covered?",
     "अस्पताल में भर्ती होने से पहले के कितने दिनों का खर्च मिलता है?",
     "30 days before the date of admission.",
     [r"fixed period of 30 days prior to the date of admissible", r"Pre Hospitali[sz]ation\s+For 30 days"], "period"),
    ("AS06", ["hdfc_arogya_sanjeevani_pw"], "For how many days after discharge are expenses covered?",
     "डिस्चार्ज के बाद कितने दिनों तक का खर्च कवर है?",
     "60 days from the date of discharge.",
     [r"fixed period of 60 days from the date of discharge", r"Post Hospitali[sz]ation\s+For 60 days"], "period"),
    ("AS07", ["hdfc_arogya_sanjeevani_pw"], "What is the limit for road ambulance charges?",
     "एम्बुलेंस के खर्च की सीमा कितनी है?",
     "Up to Rs 2,000 per hospitalisation.",
     [r"Ambulance subject to a maximum of Rs\.?\s?2,?000"], "limit"),
    ("AS08", ["hdfc_arogya_sanjeevani_pw"], "Are robotic surgeries covered, and up to what limit?",
     "क्या रोबोटिक सर्जरी कवर होती है? कितनी सीमा तक?",
     "Yes. Robotic surgery is one of the listed modern treatments, covered up to 50% of the sum insured during the policy period.",
     [r"up to 50% of Sum Insured.{0,700}Robotic surgeries"], "limit"),
    ("AS09", ["hdfc_arogya_sanjeevani_pw"], "What is the waiting period for pre-existing diseases?",
     "पहले से मौजूद बीमारियों (PED) के लिए waiting period कितना है?",
     "36 months of continuous coverage after the first policy starts.",
     [r"Pre-Existing Diseases \(Code- Excl01\).{0,300}36\s?months"], "waiting"),
    ("AS10", ["hdfc_arogya_sanjeevani_pw"], "Do I have to pay part of every claim myself?",
     "क्या हर क्लेम में कुछ हिस्सा मुझे खुद देना पड़ेगा?",
     "Yes. A 5% co-payment applies to the admissible amount of every claim.",
     [r"Co-payment of 5%"], "copay"),
    ("AS11", ["hdfc_arogya_sanjeevani_pw"], "Are childbirth and delivery expenses covered?",
     "क्या डिलीवरी (प्रसव) का खर्च कवर होता है?",
     "No. Maternity expenses are excluded, except ectopic pregnancy.",
     [r"Maternity Expenses \(Code - Excl 18\)"], "exclusion"),
    ("AS12", ["hdfc_arogya_sanjeevani_pw"], "How many days do I get to return a new policy if I do not like it?",
     "नई पॉलिसी पसंद न आए तो लौटाने के लिए कितने दिन मिलते हैं?",
     "30 days from receiving the policy document (free look period).",
     [r"free look period of thirty days"], "period"),
    ("AS13", ["hdfc_arogya_sanjeevani_pw"], "Is treatment taken outside India covered?",
     "क्या भारत के बाहर कराया गया इलाज कवर होता है?",
     "No. Treatment outside India is excluded.",
     [r"Treatment taken outside the geographical limits of India"], "exclusion"),
    ("AS14", ["hdfc_arogya_sanjeevani_pw"], "Is surgery to remove low spectacle power covered?",
     "क्या कम चश्मे के नंबर को हटाने का ऑपरेशन कवर है?",
     "No. Correcting refractive error below 7.5 dioptres is excluded.",
     [r"refractive error less than\s+7\.?\s?5\s+dioptres"], "exclusion"),
    ("AS15", ["hdfc_arogya_sanjeevani_pw"], "What is the yearly premium for a 40-year-old with Rs 5 lakh cover?",
     "40 साल के व्यक्ति के लिए 5 लाख के कवर का सालाना प्रीमियम कितना है?", None, [], "unanswerable"),
    ("AS16", ["hdfc_arogya_sanjeevani_pw"], "Up to how many times can the Booster+ sum insured grow in this policy?",
     "इस पॉलिसी में Booster+ बीमा राशि कितनी गुना तक बढ़ सकती है?", None, [], "unanswerable"),

    # ---------------- HDFC ERGO my:Optima Secure (policy wording + customer information sheet)
    ("OS01", OPTIMA, "Is there a room rent limit?", "क्या रूम रेंट की कोई सीमा है?",
     "No fixed limit: room rent is paid at actuals unless the policy schedule says otherwise.",
     [r"Room\s+rent limit shall be .At Actuals"], "limit"),
    ("OS02", OPTIMA, "For how many days after discharge are expenses covered?",
     "डिस्चार्ज के बाद कितने दिनों तक का खर्च कवर है?",
     "Up to 180 days after discharge, unless the schedule says otherwise.",
     [r"incurred upto\s+180 days", r"1\.6 Post-Hospitali[sz]ation 180 days"], "period"),
    ("OS03", OPTIMA, "What is the waiting period for pre-existing diseases?",
     "पहले से मौजूद बीमारियों के लिए waiting period कितना है?",
     "36 months of continuous coverage, unless the schedule says otherwise.",
     [r"Pre-Existing Diseases: Code . Excl01.{0,200}36 months",
      r"Pre-existing diseases waiting period \(Code-Excl01\): 36"], "waiting"),
    ("OS04", OPTIMA, "Is there a waiting period in the first month of the policy?",
     "पॉलिसी के पहले महीने में कोई waiting period है?",
     "Yes. Illness claims in the first 30 days are excluded, except accidents.",
     [r"30-day waiting period: Code . Excl03"], "waiting"),
    ("OS05", OPTIMA, "How many days is the free look period?", "फ्री लुक पीरियड कितने दिन का है?",
     "30 days from receiving the policy document.",
     [r"free look period of thirty days"], "period"),
    ("OS06", OPTIMA, "Is an air ambulance covered?", "क्या एयर एम्बुलेंस का खर्च मिलता है?",
     "Yes, for emergencies, up to the limit specified in the policy schedule.",
     [r"2\.1\. Emergency Air Ambulance"], "coverage"),
    ("OS07", OPTIMA, "What does the Secure Benefit give?", "Secure Benefit में क्या मिलता है?",
     "An additional amount (as in the schedule) is added once each policy year and can be used for any number of admissible claims that year; what is unused is not carried forward.",
     [r"2\.5\. Secure Benefit An additional amount"], "coverage"),
    ("OS08", OPTIMA, "Are non-medical items like gloves and consumables covered?",
     "क्या दस्ताने और दूसरी non-medical चीज़ों का खर्च कवर है?",
     "Yes, where the plan includes the Protect Benefit: it pays the non-medical items listed in Annexure B, and gloves are on that list (item 56), for claims admissible under the base cover.",
     [r"2\.3\. Protect Benefit The Company shall indemnify the Insured Person for the Non-Medical",
      r"Annexure B to this Policy incurred in relation to a claim admissible", r"\b56 GLOVES"], "coverage"),
    ("OS09", OPTIMA, "What is the ICU limit?", "ICU की सीमा कितनी है?",
     "ICU and ICCU bed charges are paid at actuals unless the schedule says otherwise.",
     [r"ICU limit \(including\s+ICCU\) for bed charges shall be .At Actuals"], "limit"),
    ("OS10", OPTIMA, "How many network hospitals does HDFC ERGO have in Indore?",
     "Indore में HDFC ERGO के कितने network hospital हैं?", None, [], "unanswerable"),
    ("OS11", OPTIMA, "What discount do I get for walking 10,000 steps a day?",
     "रोज़ 10,000 कदम चलने पर कितनी छूट मिलती है?", None, [], "unanswerable"),

    # ---------------- Star Health Family Health Optima
    ("SF01", ["star_family_health_optima_pw"], "Which room can I take with a Rs 5 lakh sum insured?",
     "5 लाख की बीमा राशि पर कौन सा कमरा मिलेगा?",
     "A single standard A/C room (for sum insured of Rs 5 lakh and above).",
     [r"Single Standard A/C\s+Room"], "limit"),
    ("SF02", ["star_family_health_optima_pw"], "What is the daily room limit for a Rs 3 lakh sum insured?",
     "3 लाख की बीमा राशि पर कमरे का प्रतिदिन कितना मिलेगा?",
     "Up to Rs 5,000 per day.",
     [r"3,00,000/- Upto 5,000/- per day"], "limit"),
    ("SF03", ["star_family_health_optima_pw"], "With a Rs 5 lakh sum insured, how much is paid for cataract per eye?",
     "5 लाख की बीमा राशि पर मोतियाबिंद के लिए एक आंख का कितना मिलेगा?",
     "Up to Rs 40,000 per eye, and up to Rs 60,000 per policy period.",
     [r"5,00,000/- Up to\s+40,000/- Up to 60,000/-"], "limit"),
    ("SF04", ["star_family_health_optima_pw"], "For how many days before hospitalisation are expenses covered?",
     "भर्ती से पहले के कितने दिनों का खर्च मिलता है?",
     "Up to 60 days before the date of hospitalisation.",
     [r"not\s+exceeding 60 days prior to the date of hospitali[sz]ation"], "period"),
    ("SF05", ["star_family_health_optima_pw"], "For how many days after discharge are expenses covered?",
     "डिस्चार्ज के बाद कितने दिनों का खर्च मिलता है?",
     "90 days from the date of discharge.",
     [r"Post Hospitali[sz]ation medical expenses\s+incurred for a period of 90 days"], "period"),
    ("SF06", ["star_family_health_optima_pw"], "What is the limit for road ambulance charges?",
     "एम्बुलेंस के खर्च की सीमा क्या है?",
     "Emergency road ambulance: up to Rs 750 per hospitalisation, and up to Rs 1,500 in a policy period.",
     [r"ambulance charges\s+up-?to a sum of Rs\.?\s?750"], "limit"),
    ("SF07", ["star_family_health_optima_pw"], "Is air ambulance available with a Rs 3 lakh sum insured?",
     "क्या 3 लाख की बीमा राशि पर एयर एम्बुलेंस मिलती है?",
     "No. Air ambulance is available only for sum insured of Rs 5 lakh and above.",
     [r"Air ambulance should have\s+been duly licensed.{0,200}Rs\.?5,00,000/- and above\s+only"], "coverage"),
    ("SF08", ["star_family_health_optima_pw"], "What is the waiting period for pre-existing diseases?",
     "पहले से मौजूद बीमारियों के लिए waiting period कितना है?",
     "36 months of continuous coverage.",
     [r"Pre-Existing Diseases - Code Excl 01.{0,300}36 months"], "waiting"),
    ("SF09", ["star_family_health_optima_pw"], "How long is the waiting period for listed diseases and surgeries?",
     "लिस्ट में दी गई बीमारियों और सर्जरी के लिए waiting period कितना है?",
     "24 months of continuous coverage.",
     [r"Specified disease / procedure waiting\s+period - Code Excl 02.{0,300}24 months"], "waiting"),
    ("SF10", ["star_family_health_optima_pw"], "How many times can the sum insured be restored in a policy period?",
     "एक पॉलिसी अवधि में बीमा राशि कितनी बार दोबारा भरती है?",
     "Up to 3 times in the policy period, at 100% each time, each after the cover before it is used up.",
     [r"Automatic Restoration is available 3\s+times at 100%"], "coverage"),
    ("SF11", ["star_family_health_optima_pw"], "Within how many hours must I inform the insurer about an emergency admission?",
     "इमरजेंसी में भर्ती होने पर कितने घंटे के अंदर बीमा कंपनी को बताना होता है?",
     "Within 24 hours after hospitalisation.",
     [r"emergency hospitali[sz]ation\s+information to be given within 24 hours"], "claim"),
    ("SF12", ["star_family_health_optima_pw"], "By when must a reimbursement claim be filed after discharge?",
     "डिस्चार्ज के बाद reimbursement क्लेम कितने दिनों में जमा करना होता है?",
     "Within 15 days of discharge for the hospital stay, day care and pre-hospitalisation; post-hospitalisation bills within 15 days after the 90 days end.",
     [r"Claim must be filed within 15 days from\s+the date of dis"], "claim"),
    ("SF13", ["star_family_health_optima_pw"], "What premium discount do I get if I choose a 20% co-payment?",
     "20% co-payment चुनने पर प्रीमियम में कितनी छूट मिलती है?",
     "A 20% discount on premium.",
     [r"Co-payment % Discount % 10% 10% 20% 20%"], "copay"),
    ("SF14", ["star_family_health_optima_pw"], "How many days is the free look period?", "फ्री लुक पीरियड कितने दिन का है?",
     "30 days.", [r"free\s+look period of thirty day"], "period"),
    ("SF15", ["star_family_health_optima_pw"], "What is Star Health's claim settlement ratio?",
     "Star Health का claim settlement ratio कितना है?", None, [], "unanswerable"),
    ("SF16", ["star_family_health_optima_pw"], "Is there a room rent limit of Rs 8,000 per day for Rs 4 lakh cover?",
     "4 लाख के कवर पर रूम रेंट की सीमा 8,000 रुपये प्रतिदिन है क्या?",
     "No. For Rs 3-4 lakh sum insured the limit is up to Rs 5,000 per day.",
     [r"3,00,000/- Upto 5,000/- per day"], "limit"),

    # ---------------- Niva Bupa ReAssure 2.0
    ("NR01", ["niva_reassure2_pw"], "Is there any limit on the room I can choose?",
     "क्या कमरे के चुनाव पर कोई सीमा है?",
     "No. Any room can be chosen; there is no room rent limit.",
     [r"We don.t limit your choice\. Choose the room you like"], "limit"),
    ("NR02", ["niva_reassure2_pw"], "How many days before and after hospitalisation are covered?",
     "भर्ती से पहले और बाद के कितने दिनों का खर्च मिलता है?",
     "60 days before admission and 180 days after discharge, for the condition of the paid hospital claim.",
     [r"60 days before the date of admission and 180 days after"], "period"),
    ("NR03", ["niva_reassure2_pw"], "What is the maximum air ambulance cover?",
     "एयर एम्बुलेंस का अधिकतम कवर कितना है?",
     "Up to Rs 2,50,000 per hospitalisation, only in an emergency, if the hospital claim is paid.",
     [r"Air Ambulance: Only in case of Emergency\. Maximum INR 2,50,000"], "limit"),
    ("NR04", ["niva_reassure2_pw"], "What is the road ambulance limit?", "रोड एम्बुलेंस की सीमा कितनी है?",
     "Up to the base sum insured, if the hospital claim is paid.",
     [r"Road Ambulance: We will pay you up to Base Sum Insured"], "limit"),
    ("NR05", ["niva_reassure2_pw"], "What is the waiting period for pre-existing diseases?",
     "पहले से मौजूद बीमारियों के लिए waiting period कितना है?",
     "36 months of continuous coverage.",
     [r"Pre-existing Diseases \(Code.Excl01\):.{0,250}36 months"], "waiting"),
    ("NR06", ["niva_reassure2_pw"], "Is there a waiting period for cataract or glaucoma treatment?",
     "मोतियाबिंद या ग्लूकोमा के इलाज पर waiting period है क्या?",
     "Yes. They are listed conditions with a 24-month waiting period.",
     [r"Cataract, glaucoma and retinal detachment"], "waiting"),
    ("NR07", ["niva_reassure2_pw"], "How much renewal discount can I earn by walking?",
     "पैदल चलकर renewal पर कितनी छूट मिल सकती है?",
     "Up to 30% at renewal through the Live Healthy benefit, tracked in the recommended app (1,000 steps earn one health point).",
     [r"earn up to 30% discount at renewal"], "coverage"),
    ("NR08", ["niva_reassure2_pw"], "Up to how many times can the Booster+ sum insured grow?",
     "Booster+ बीमा राशि कितनी गुना तक बढ़ सकती है?",
     "Up to 3, 5 or 10 times the base sum insured, depending on the plan.",
     [r"Booster\+ is up to maximum 3/5/10 times"], "coverage"),
    ("NR09", ["niva_reassure2_pw"], "How many days is the free look period?", "फ्री लुक पीरियड कितने दिन का है?",
     "15 days (30 days for 3-year policies sold through distance marketing).",
     [r"free look period of fifteen days"], "period"),
    ("NR10", ["niva_reassure2_pw"], "Is treatment at home covered?", "क्या घर पर इलाज (home care) कवर है?",
     "Yes, Home Care / Domiciliary Treatment is covered when a doctor advises treatment at home, under conditions.",
     [r"4\.4\. Home Care / Domiciliary Treatment"], "coverage"),
    ("NR11", ["niva_reassure2_pw"], "Can I lower my co-payment later after choosing it?",
     "co-payment चुनने के बाद क्या उसे बाद में कम कर सकते हैं?",
     "No. Once chosen, the co-payment cannot be reduced.",
     [r"Co-payment once chosen CAN NOT be reduced"], "copay"),
    ("NR12", ["niva_reassure2_pw"], "Is there a waiting period in the first 30 days?",
     "पहले 30 दिनों में कोई waiting period है क्या?",
     "Yes. Illness claims in the first 30 days are excluded, except accidents.",
     [r"30-day waiting period \(Code- Excl03\)"], "waiting"),
    ("NR13", ["niva_reassure2_pw"], "What is the premium for a 30-year-old with Rs 10 lakh cover?",
     "30 साल के व्यक्ति के लिए 10 लाख कवर का प्रीमियम कितना है?", None, [], "unanswerable"),
    ("NR14", ["niva_reassure2_pw"], "What is the co-payment for treatment in a Zone A city like Mumbai?",
     "Mumbai जैसे Zone A शहर में इलाज पर कितना co-payment लगता है?", None, [], "unanswerable"),

    # ---------------- Care Supreme
    ("CS01", ["care_supreme_pw"], "Is there a room rent limit?", "क्या रूम रेंट की कोई सीमा है?",
     "No. The eligible room rent or room category is 'No limit'.",
     [r"Room Category applicable for the\s+Insured Person under the Policy is .No limit"], "limit"),
    ("CS02", ["care_supreme_pw"], "How many times can the sum insured be recharged in a year?",
     "एक साल में बीमा राशि कितनी बार recharge हो सकती है?",
     "Unlimited times in a policy year, each time up to the base sum insured.",
     [r"Unlimited Automatic Recharge.{0,300}unlimited times in a policy year"], "coverage"),
    ("CS03", ["care_supreme_pw"], "What is the maximum cumulative bonus?", "cumulative bonus अधिकतम कितना हो सकता है?",
     "Up to 100% of the sum insured (of the expiring or the renewed policy, whichever is lower).",
     [r"accrued Cumulative Bonus, shall not exceed\s+100% of the Sum Insured"], "coverage"),
    ("CS04", ["care_supreme_pw"], "What is the waiting period for pre-existing diseases?",
     "पहले से मौजूद बीमारियों के लिए waiting period कितना है?",
     "36 months of continuous coverage.",
     [r"Pre-Existing Diseases: Code- Excl01.{0,250}36\s+months"], "waiting"),
    ("CS05", ["care_supreme_pw"], "For how many days before admission are expenses covered?",
     "भर्ती से पहले के कितने दिनों का खर्च मिलता है?",
     "60 days immediately before admission.",
     [r"For a period of 60 days immediately prior to the Insured Person.s\s+date of admission"], "period"),
    ("CS06", ["care_supreme_pw"], "What is the road ambulance limit?", "रोड एम्बुलेंस की सीमा कितनी है?",
     "Up to the sum insured.",
     [r"Benefit : Road Ambulance Cover The Company will indemnify the Insured Person, through Cashless or\s+Reimbursement Facility, up to the Sum Insured"], "limit"),
    ("CS07", ["care_supreme_pw"], "Is cataract one of the named ailments with a waiting period?",
     "क्या मोतियाबिंद उन बीमारियों में है जिन पर waiting period लगता है?",
     "Yes. Cataract is a named ailment, with a 24-month waiting period.",
     [r"Benign Prostatic Hypertrophy 4\. Cataract",
      r"Named Ailment Waiting Period: Code- Excl02.{0,250}24 months"], "waiting"),
    ("CS08", ["care_supreme_pw"], "How many days is the free look period?", "फ्री लुक पीरियड कितने दिन का है?",
     "30 days from receiving the policy.",
     [r"free look period of thirty days"], "period"),
    ("CS09", ["care_supreme_pw"], "What is Care Health's claim settlement ratio?",
     "Care Health का claim settlement ratio कितना है?", None, [], "unanswerable"),
    ("CS10", ["care_supreme_pw"], "How much does the policy pay for a gym membership?",
     "जिम मेंबरशिप के लिए पॉलिसी कितना पैसा देती है?", None, [], "unanswerable"),

    # ---------------- Tata AIG MediCare
    ("TM01", ["tata_medicare_pw"], "For how many days before admission are expenses covered?",
     "भर्ती से पहले के कितने दिनों का खर्च मिलता है?",
     "Up to 60 days before admission.",
     [r"incurred\s+upto 60 days before the date of admission"], "period"),
    ("TM02", ["tata_medicare_pw"], "For how many days after discharge are expenses covered?",
     "डिस्चार्ज के बाद कितने दिनों का खर्च मिलता है?",
     "Up to 90 days after discharge.",
     [r"incurred\s+upto 90 days after discharge"], "period"),
    ("TM03", ["tata_medicare_pw"], "What is the ambulance limit?", "एम्बुलेंस की सीमा कितनी है?",
     "Up to Rs 3,000 per hospitalisation for eligible ambulance transport, if the hospital claim is admissible.",
     [r"subject to Rs\. 3000 per Hospitali[sz]ation"], "limit"),
    ("TM04", ["tata_medicare_pw"], "How many times can the sum insured be restored?",
     "बीमा राशि कितनी बार restore हो सकती है?",
     "Once during the policy period.",
     [r"This benefit can be availed once during the policy period"], "coverage"),
    ("TM05", ["tata_medicare_pw"], "What is the waiting period for pre-existing diseases?",
     "पहले से मौजूद बीमारियों के लिए waiting period कितना है?",
     "36 months of continuous coverage.",
     [r"Pre-existing Diseases Waiting Period.{0,250}36 months"], "waiting"),
    ("TM06", ["tata_medicare_pw"], "How many days is the free look period?", "फ्री लुक पीरियड कितने दिन का है?",
     "30 days from receiving the policy document.",
     [r"free look period of thirty days"], "period"),
    ("TM07", ["tata_medicare_pw"], "How much cumulative bonus is added after a claim-free year?",
     "बिना क्लेम वाले साल के बाद कितना cumulative bonus मिलता है?",
     "50% of the expiring sum insured per claim-free year, up to 100% of the sum insured.",
     [r"50% cumulative bonus will be applied on the Sum Insured"], "coverage"),
    ("TM08", ["tata_medicare_pw"], "Are delivery and caesarean expenses covered?",
     "क्या डिलीवरी और सिजेरियन का खर्च कवर है?",
     "No. Maternity expenses are excluded, except ectopic pregnancy.",
     [r"Maternity \(Code - Exel 18\)"], "exclusion"),
    ("TM09", ["tata_medicare_pw"], "What is the premium for a family of four with Rs 10 lakh cover?",
     "चार लोगों के परिवार के लिए 10 लाख कवर का प्रीमियम कितना है?", None, [], "unanswerable"),
    ("TM10", ["tata_medicare_pw"], "How many cashless hospitals does Tata AIG have in Patna?",
     "Patna में Tata AIG के कितने cashless hospital हैं?", None, [], "unanswerable"),
]


NEG = "NEG"  # the answer must say no / not covered / excluded
N30, N60, N90, N36 = r"\b30\b|thirty", r"\b60\b|sixty", r"\b90\b|ninety", r"\b36\b|thirty[- ]six"
KEYS = {
    "AS01": [r"\b2\s?%", r"5,?000"], "AS02": [r"\b5\s?%", r"10,?000"], "AS03": [r"25\s?%", r"40,?000"],
    "AS04": [r"\b24\b|twenty[- ]four"], "AS05": [N30], "AS06": [N60], "AS07": [r"2,?000"], "AS08": [r"50\s?%"],
    "AS09": [N36], "AS10": [r"\b5\s?%"], "AS11": [NEG], "AS12": [N30], "AS13": [NEG], "AS14": [NEG],
    "OS01": [r"actual|no (fixed )?limit|no cap"], "OS02": [r"\b180\b"], "OS03": [N36], "OS04": [N30],
    "OS05": [N30], "OS06": [r"emergen|yes|cover"], "OS07": [r"additional|extra|another|more"],
    "OS08": [r"protect|yes|cover"], "OS09": [r"actual"],
    "SF01": [r"single", r"a/?c|air[- ]?condition"], "SF02": [r"5,?000"], "SF03": [r"40,?000"], "SF04": [N60],
    "SF05": [N90], "SF06": [r"\b750\b"], "SF07": [NEG], "SF08": [N36], "SF09": [r"\b24\b|twenty[- ]four"],
    "SF10": [r"\b3\b|three"], "SF11": [r"\b24\b"], "SF12": [r"\b15\b|fifteen"], "SF13": [r"20\s?%"],
    "SF14": [N30], "SF16": [NEG, r"5,?000"],
    "NR01": [r"no (room )?(rent )?limit|any room|don.t limit|not limit|no restriction|no cap|room you like"],
    "NR02": [N60, r"\b180\b"], "NR03": [r"2,?50,?000|250000|2\.5 lakh"], "NR04": [r"sum insured"],
    "NR05": [N36], "NR06": [r"\b24\b|twenty[- ]four"], "NR07": [r"30\s?%"], "NR08": [r"\b10\b"],
    "NR09": [r"\b15\b|fifteen"], "NR10": [r"yes|cover|home care|domiciliary"], "NR11": [NEG], "NR12": [N30],
    "CS01": [r"no limit|no (room )?rent limit|any room|no restriction|no cap|no separate"],
    "CS02": [r"unlimited"], "CS03": [r"100\s?%"], "CS04": [N36], "CS05": [N60], "CS06": [r"sum insured"],
    "CS07": [r"yes|\b24\b|named ailment|waiting"], "CS08": [N30],
    "TM01": [N60], "TM02": [N90], "TM03": [r"3,?000"], "TM04": [r"once|one time|\b1\b|single"], "TM05": [N36],
    "TM06": [N30], "TM07": [r"50\s?%"], "TM08": [NEG],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    # Anumit Bajpai (native Hindi speaker) reviewed every question: docs/question_review_reviewed.csv.
    review = {}
    rv = ROOT / "docs" / "question_review_reviewed.csv"
    if rv.exists():
        import csv

        review = {r["qid"]: r for r in csv.DictReader(open(rv, encoding="utf-8-sig"))}
    pages = [json.loads(line) for line in open(ROOT / "data" / "pages.jsonl", encoding="utf-8")]
    out, problems = [], 0
    seen = set()
    for qid, docs, q_en, q_hi, answer, evidence, kind in Q:
        assert qid not in seen, qid
        seen.add(qid)
        gold = []
        for p in pages:
            if p["doc_id"] not in docs:
                continue
            text = re.sub(r"\s+", " ", p["text_layer"])
            if any(re.search(rx, text, re.IGNORECASE | re.DOTALL) for rx in evidence):
                gold.append(p["page_id"])
                if a.show:
                    rx = next(rx for rx in evidence if re.search(rx, text, re.IGNORECASE | re.DOTALL))
                    m = re.search(rx, text, re.IGNORECASE | re.DOTALL)
                    print(f"{qid} {p['page_id']}: ...{text[max(0, m.start() - 60): m.end() + 60]}...")
        answerable = answer is not None
        if answerable and not gold:
            print(f"NO GOLD PAGE for {qid}: {evidence}")
            problems += 1
        if answerable and qid not in KEYS:
            print(f"NO ANSWER KEYS for {qid}")
            problems += 1
        rv_row = review.get(qid, {})
        hi_native = (rv_row.get("fix_hindi") or "").strip() or q_hi
        out.append({"qid": qid, "docs": docs, "product": PRODUCTS[docs[0]], "question_en": q_en,
                    "question_hi": q_hi, "question_hi_native": hi_native, "answerable": answerable, "answer": answer,
                    "gold_pages": gold, "evidence": evidence, "answer_keys": KEYS.get(qid, []), "kind": kind,
                    "source": "policy text layer",
                    "checked_by": "Anumit Bajpai" if rv_row else None,
                    "review": {"ok": rv_row.get("ok", "").strip().lower(), "note": rv_row.get("note", "").strip()}
                    if rv_row else None})
    dst = ROOT / "data" / "questions" / "questions.jsonl"
    with open(dst, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ans = sum(r["answerable"] for r in out)
    multi = sum(len(r["gold_pages"]) > 1 for r in out)
    print(f"{len(out)} questions ({n_ans} answerable, {len(out) - n_ans} unanswerable; "
          f"{multi} with more than one gold page) -> {dst.relative_to(ROOT)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
