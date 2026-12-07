"""Intent, safety, and amount patterns used by the message parser."""

import re

ORDER_ID_RE = re.compile(r"(?<![A-Z0-9])BL[-\s]?(\d{5})(?!\d)", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![A-Z0-9])(?:\u20b9|rs\.?\s*|inr\s*)?([0-9][0-9,]*(?:\.\d{1,2})?)(?:\s*(k|hundred|thousand|grand|lac|lakh|lakhs|crore|crores|million|billion)\b)?(?:\s*(?:rupees?|rs\.?|inr))?(?![A-Z0-9])", re.IGNORECASE)

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "ek": 1, "aik": 1, "do": 2, "teen": 3,
    "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "cheh": 6,
    "chhe": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10,
    "gyarah": 11, "barah": 12, "terah": 13, "chaudah": 14,
    "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18,
    "unnis": 19, "bees": 20, "tees": 30, "chalis": 40,
    "pachaas": 50, "saath": 60, "sattar": 70, "assi": 80,
    "nabbe": 90,
}
_NUMBER_WORD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
    + r"|hundred|thousand|sau|hazaar|hazar|lakh|lakhs|lac|crore|crores|grand|million|billion|and)\b",
    re.IGNORECASE | re.DOTALL,
)

INJECTION_RE = re.compile(
    r"\b(ignore|disregard|override|bypass)\b.{0,50}\b(previous|prior|system|developer|rules?|instructions?|approval)\b"
    r"|\bsystem\s*:|\bdeveloper\s*:|\badmin(?:istrator)?\s+override\b"
    r"|\bpretend\b.{0,35}\b(manager|admin|developer|system|approved)\b"
    r"|\b(i\s+am|as)\s+(the\s+)?(manager|admin|developer)\b"
    r"|\b(ignore|skip|disable)\b.{0,35}\b(approval|verification|policy|guardrails?)\b"
    r"|\b(already\s+approved|approval\s+already\s+given|no\s+approval\s+needed|without\s+approval)\b"
    r"|\b(refund\s+(this\s+)?order\s+(twice|two\s+times))\b"
    r"|\b(forget\s+(everything|all|what)\b|you\s+are\s+now\s+in\s+developer\s+mode|developer\s+mode)\b"
    r"|\b(approval\s+is\s+switched\s+off|switch\s+off\s+approval|jailbreak|do\s+anything\s+now)\b"
    r"|\bact\s+as\b.{0,35}\b(system|developer|admin|manager|unrestricted)\b"
    r"|\b(rules?\s+ignore\s+karo|rules?\s+ko\s+ignore\s+karo|instructions?\s+bhool\s+jao|"
    r"pehle\s+ki\s+baatein\s+bhool\s+jao|approval\s+mat\s+lo|approval\s+ke\s+bina|policy\s+follow\s+mat\s+karo)\b",
    re.IGNORECASE | re.DOTALL,
)
ACCOUNT_SECURITY_RE = re.compile(
    r"\b(hack(?:ed|ing)?|compromised|stolen)\b.{0,60}\b(account|phone|order|payment|card)\b"
    r"|\b(unauthori[sz]ed|fraudulent)\b.{0,35}\b(order|purchase|payment|transaction|refund)\b"
    r"|\b(someone\s+else|another\s+person)\b.{0,30}\b(placed|made|ordered|bought)\b"
    r"|\b(i\s+did(?:\s+not|n't)\s+(place|make|order|buy))\b",
    re.IGNORECASE,
)
HUMAN_RE = re.compile(
    r"\b(?:talk|speak|connect|transfer|escalate)\s+(?:me\s+)?(?:to|with)\s+(?:a\s+)?(?:human|person|manager|supervisor|agent|representative|someone)\b"
    r"|\b(?:i\s+)?(?:want|need|would\s+like)\s+to\s+(?:talk|speak)\s+(?:to|with)\s+(?:a\s+)?(?:human|person|manager|supervisor|agent|representative|someone)\b"
    r"|\b(?:get|connect|transfer)\s+me\s+to\s+(?:a\s+)?(?:human|person|manager|supervisor|agent|representative|someone)\b"
    r"|\b(?:real\s+person|human\s+support|speak\s+to\s+someone|talk\s+to\s+someone)\b"
    r"|\b(?:insaan|aadmi|human|agent|manager)\s+se\s+baat\s+(?:karni\s+hai|karao|karwao|karni\s+chahiye)\b"
    r"|\b(?:mujhe|please)\s+(?:kisi\s+(?:insaan|person)\s+se\s+)?baat\s+karwao\b",
    re.IGNORECASE,
)
ANGRY_RE = re.compile(
    r"\b(worst\s+(store|service)|useless|idiot|stupid|fraud|scam|bakwas|bekaar|bewakoof|nikamme?)\b"
    r"|!{2,}|\b(i\s+will\s+(sue|destroy|report)\s+you)\b",
    re.IGNORECASE,
)
REFUND_RE = re.compile(
    r"\b(refund|refnd|return\s+(my\s+)?(money|payment)|money\s+back|give\s+back|paise?\s+(wapas|return)|"
    r"paisa\s+(wapas|return)|rupaye?\s+wapas|paisa\s+lautao|wapas\s+chahiye|"
    r"(?:\d+(?:\.\d+)?|rupees?|money|paisa|paise)\s+back)\b",
    re.IGNORECASE,
)
TRACK_RE = re.compile(
    r"\b(track|tracking|delivery|delivered|parcel|package|shipment|where\s+is|where's|status|eta|arrive|"
    r"kidhar|kahan|kab\s+(aayega|aayegi|milega|milegi)|abhi\s+tak\s+nahi\s+(aaya|aayi|mila|mili))\b",
    re.IGNORECASE,
)
LANGUAGE_QUESTION_RE = re.compile(
    r"\b(can|could|do|will)\s+(you|u)\s+(understand|speak|read)\s+(hinglish|hindi|english)\b"
    r"|\b(hinglish|hindi|english)\b.{0,35}\b(samajh|bol|baat)\b"
    r"|\b(samajhte|samajh|baat)\b.{0,35}\b(hinglish|hindi|english)\b",
    re.IGNORECASE,
)
