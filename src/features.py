"""
Feature extraction shared by the dataset generator, the notebooks and the app.

Turns a clause (plain text) into the numeric features the regression /
risk models use. Pure regex + counting - no external APIs.
"""
import re
import math

# Phrases that make a clause one-sided / risky for the party signing it
ONE_SIDED_PHRASES = [
    "sole discretion",
    "without prior notice",
    "irrevocably",
    "unlimited liability",
    "in perpetuity",
    "waives all rights",
    "at any time without cause",
    "shall not be entitled to any compensation",
    "without any limitation",
    "regardless of fault",
    "non-refundable",
    "final and binding on the",
]

MUTUAL_PHRASES = ["each party", "both parties", "mutually", "either party", "the parties shall"]

CAP_PHRASES = ["shall not exceed", "capped at", "limited to an amount", "maximum aggregate liability"]

FEATURE_COLUMNS = [
    "word_count",
    "shall_count",
    "days_period",
    "duration_months",
    "log_penalty",
    "one_sided_count",
    "is_mutual",
    "has_cap",
]

_amount_re = re.compile(r"(?:inr|rs\.?|₹)\s*([\d,]+)", re.I)
_numbers = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), range(21)))
_number = r"(?:\d+|" + "|".join(_numbers) + r"|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_numbers.update(dict(zip("thirty forty fifty sixty seventy eighty ninety".split(), range(30, 100, 10))))
_days_re = re.compile(r"\b(" + _number + r")\s*\)?\s*days?\b", re.I)
_dur_re = re.compile(r"\b(" + _number + r")\s*\)?\s*(months?|years?)\b", re.I)

def number_value(value):
    return int(value) if value.isdigit() else _numbers[value.lower()]


def parse_amount(text):
    """Largest rupee amount in the text (0 if none)."""
    vals = []
    for m in _amount_re.findall(text):
        digits = m.replace(",", "")
        if digits.isdigit():
            vals.append(int(digits))
    return max(vals) if vals else 0


def extract_features(text):
    t = text.lower()
    m_days = _days_re.search(t)
    m_dur = _dur_re.search(t)
    duration = 0
    if m_dur:
        duration = number_value(m_dur.group(1)) * (12 if m_dur.group(2).startswith("year") else 1)
    penalty = parse_amount(t)
    return {
        "word_count": len(t.split()),
        "shall_count": len(re.findall(r"\bshall\b", t)),
        "days_period": number_value(m_days.group(1)) if m_days else 0,
        "duration_months": duration,
        "log_penalty": round(math.log10(penalty + 1), 4),
        "one_sided_count": sum(t.count(p) for p in ONE_SIDED_PHRASES),
        "is_mutual": int(any(p in t for p in MUTUAL_PHRASES)),
        "has_cap": int(any(p in t for p in CAP_PHRASES)),
    }


def flagged_phrases(text):
    t = text.lower()
    return [p for p in ONE_SIDED_PHRASES if p in t]


# Review telemetry is intentionally separate from the legacy trained features.
# A clause can contain several unrelated periods; do not silently feed a new
# maximum-duration definition into the existing saved risk models.
_REVIEW_DURATION = re.compile(
    r"\b(\d+|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|" +
    "|".join(_numbers) + r")\s*(?:\((\d+)\)\s*)?(months?|years?)\b", re.I)

def review_durations(text):
    """All stated month/year periods, converted to months, in text order."""
    values = []
    for match in _REVIEW_DURATION.finditer(text):
        words, digits, unit = match.groups()
        if digits:
            value = int(digits)
        elif words.isdigit():
            value = int(words)
        else:
            value = sum(_numbers[w] for w in re.split(r"[- ]", words.lower()))
        values.append(value * (12 if unit.lower().startswith("year") else 1))
    return values
