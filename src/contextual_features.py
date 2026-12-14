"""Additional telemetry; legacy trained feature schema stays unchanged."""
import re
from features import extract_features

NUM = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
NUM.update(dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20,100,10))))
WORDS = "(?:" + "|".join([*NUM, "hundred", "and"]) + ")"
NUMBER = r"(?:\d+|" + WORDS + r"(?:[ -]+" + WORDS + r")*)"
PERIOD = re.compile(r"\b("+NUMBER+r")(?:\s*\((\d+)\))?\s+(days?|months?|years?)\b",re.I)

def value(s):
    if s.isdigit(): return int(s)
    n=0
    for w in re.split(r"[ -]+",s.lower()):
        if w=="hundred": n=max(n,1)*100
        elif w!="and": n+=NUM[w]
    return n

def periods(text):
    return [(int(m.group(2)) if m.group(2) else value(m.group(1)),m.group(3).lower()) for m in PERIOD.finditer(text)]

def contextual(text, flags=()):
    p=periods(text)
    notice=[]
    for sentence in re.split(r"[.;\n]",text):
        if re.search(r"\bnotice\b",sentence,re.I):
            notice.extend(n for n,u in periods(sentence) if u.startswith("day"))
    diff=max(notice)-min(notice) if len(notice)>1 else 0
    return {"contextual_risk_count":len(set(flags)), "notice_period_difference":diff,
            "days_periods":[n for n,u in p if u.startswith("day")],
            "duration_months_all":[n*(12 if u.startswith("year") else 1) for n,u in p if not u.startswith("day")]}

def enhanced_features(text, flags=()):
    base=extract_features(text)
    extra=contextual(text,flags)
    base.update({"contextual_risk_count":extra["contextual_risk_count"],
                 "notice_period_difference":extra["notice_period_difference"],
                 "max_days":max(extra["days_periods"],default=0),
                 "max_months":max(extra["duration_months_all"],default=0)})
    return base
