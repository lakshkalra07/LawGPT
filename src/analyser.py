"""
LawGPT draft analyser engine.

Loads the models trained in the notebooks (models/*.joblib) and analyses a
contract draft:  split into clauses -> clause type -> risk score & level ->
flag one-sided phrases -> suggest safer clause -> recommend missing clauses.

No internet, no API keys - everything runs on the locally trained models.
"""
import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from features import extract_features, flagged_phrases, FEATURE_COLUMNS
from contextual_features import contextual

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


_heading = re.compile(r"^\s*(?:#{1,6}\s+|(?:clause|article|section)\s+\d+\b|\d+(?:\.\d+)*(?:[.)]|\s))", re.I)
_obligation = re.compile(r"\b(?:shall|must|may|agrees?|will|is entitled|are required|reserves the right)\b", re.I)
_footer = re.compile(r"^(?:in witness whereof|signatures?\s*:|signed by\b|client\s*:|service provider\s*:)", re.I)

def clean_draft(text):
    return re.sub(r"\(\s*Expected risk\s*:[^)]*\)", "", text, flags=re.I)

def risk_level(score):
    return "Low" if score < 35 else ("Medium" if score < 60 else "High")

def split_clauses(text):
    """Preserve numbered sections and their continuation paragraphs."""
    text = clean_draft(text)
    # Explicit numbered headings can occur inline in copied PDF or web text.
    text = re.sub(r"(?i)(?=(?:clause|article|section)\s+\d+(?:\.\d+)*\s*:)", "\n", text)
    lines = text.replace("\r", "").splitlines()
    numbered = any(_heading.match(line) and not re.match(r"^\s*#\s+[^0-9]", line) for line in lines)
    parts, current = [], []
    def flush():
        if current:
            parts.append(" ".join(current))
            current.clear()
    for raw in lines:
        line = raw.strip()
        if _footer.match(line):
            flush()
            break
        if not line:
            if not numbered and current and _obligation.search(" ".join(current)):
                flush()
            continue
        if _heading.match(line):
            flush()
        line = re.sub(r"^#{1,6}\s+", "", line).replace("**", "")
        current.append(line)
    flush()
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]

# Separate review heuristics: keep the trained feature schema unchanged.
REVIEW_RULES = {
    "indefinite unilateral probation extension": r"\bextend\b[^.]{0,100}\bprobation\b[^.]{0,100}\bindefinitely\b[^.]{0,100}\bwithout\b[^.]{0,80}\bconsent\b",
    "unilateral salary reduction": r"\b(?:may|right to)\s+(?:unilaterally\s+)?(?:reduce|cut)\b[^.]{0,100}\b(?:salary|wages|pay)\b[^.]{0,100}\b(?:without\b[^.]{0,60}\bconsent|sole discretion)\b",
    "automatic financial recovery on resignation or notice breach": r"\b(?:recover|deduct|penalty of)\b[^.]{0,100}(?:₹|INR|Rs\.?)\s*[\d,]+[^.]{0,150}\b(?:notice period|resignation|resign)\b",
    "discretionary modification of terms": r"\b(?:right to|may)\s+(?:unilaterally\s+)?(?:modify|change|amend)\b[^.]{0,300}\bsole discretion\b",
    "uncapped indemnity": r"\bindemnif\w*\b[^.]{0,1000}\bwithout any (?:monetary |financial )?(?:cap|limit)\b",
    "post-termination competitive restraint": r"(?=[\s\S]*\b(?:shall not|must not)\b)(?=[\s\S]*\bcompet\w*\b)(?=[\s\S]*\b(?:following|after)\b[^.]{0,100}\b(?:termination|expiration)\b)[\s\S]+",
    "acceleration of unearned fees": r"\bacceleration\b[^.]{0,100}\bunearned fees\b",
    "unilateral arbitrator appointment": r"\bsole arbitrator\b[^.]{0,100}\bappointed by\b[^.]{0,100}\b(?:vendor|client|employer|supplier|company)(?:'s|’s)?\b",
    "unlimited liability": r"\bunlimited liability\b",
    "termination without notice": r"\bterminat\w*\b[^.]{0,180}\bwithout (?:prior )?notice\b",
    "payment withholding at sole discretion": r"\b(?:withhold|delay)\b[^.]{0,180}\bsole discretion\b",
    "forfeiture of outstanding payments": r"\bforfeit\b[^.]{0,80}\bpayments?\b",
    "unilateral modification": r"\bunilateral right\b[^.]{0,180}\b(?:modify|amend|change)\b",
    "liability for other party's negligence": r"\birrespective of whether\b[^.]{0,180}\bnegligence\b",
    "transfer of pre-existing intellectual property": r"\b(?:include|transfer|assign)\b[^.]{0,100}\bpre-existing intellectual property\b",
    "extended non-compete": r"\b(?:compet\w*|competing organisation)\b[^.]{0,180}\b(?:five|[5-9]|\d{2,})\s+years\b",
}

def review_flags(text):
    flags = []
    for label, pattern in REVIEW_RULES.items():
        for match in re.finditer(pattern, text, re.I):
            before = text[max(0, match.start()-70):match.start()]
            if re.search(r"\b(?:no|not|never|neither|prohibits?)\b[^.;]{0,35}$", before, re.I):
                continue
            flags.append(label)
            break
    return flags


HEADING_TYPES = {
    "Other — Employment Responsibilities": r"employment and responsibilities|employment duties|job responsibilities",
    "Other — Probation": r"probation(?: period)?",
    "Other — Leave and Benefits": r"leave and benefits|annual leave|employee benefits",
    "Other — Working Hours": r"working hours|work schedule",
    "Other — Employment Bond": r"employment bond|service bond|training bond",
    "Other — Salary Revision": r"salary revision|salary review",
    "Other — Notice Period": r"notice period|resignation notice",
    "Other — Performance Evaluation": r"performance evaluation|performance review",
    "Other — Renewal": r"renewal(?: and extension)?|extension",
    "Force Majeure": r"force majeure",
    "Warranty": r"warrant(?:y|ies)",
    "Other — Data Protection": r"data protection|data privacy|personal data",
    "Other — Amendment": r"unilateral modification|amendment(?: of agreement)?|modifications",
    "Indemnification": r"broad indemnity|indemnification|indemnity",
    "Payment": r"payment(?: terms| schedule)?|fees(?:,? and payment|, payment)?",
    "Confidentiality": r"confidentiality|non-disclosure",
    "Termination": r"termination",
    "Intellectual Property": r"intellectual property(?: rights)?",
    "Non-Compete": r"non[- ]compete",
    "Dispute Resolution": r"dispute resolution|arbitration",
    "Governing Law": r"governing law",
    "Limitation of Liability": r"limitation of liability",
    "Other — Scope of Services": r"scope of services|scope of work",
}

def heading_type(text):
    prefix = re.match(r"^(?:\d+(?:\.\d+)*[.)]?\s+|(?:clause|article|section)\s+\d+[.:]?\s+)", text, re.I)
    if prefix:
        for label, pattern in HEADING_TYPES.items():
            if re.match(r"(?:" + pattern + r")(?=\b|[A-Z])", text[prefix.end():], re.I):
                return label
    return None

SEVERITY = {
    "uncapped indemnity": 90, "unlimited liability": 90,
    "post-termination competitive restraint": 85, "extended non-compete": 85,
    "acceleration of unearned fees": 85, "discretionary modification of terms": 80,
    "unilateral modification": 80, "unilateral arbitrator appointment": 75,
    "indefinite unilateral probation extension": 80,
    "liability for other party's negligence": 85,
}
REVISION_GUIDANCE = {
    "uncapped indemnity": "Limit indemnity to defined claims attributable to the indemnifying party; negotiate a reasonable cap and exclusions.",
    "unlimited liability": "Negotiate a proportionate liability cap and clearly defined exceptions.",
    "unilateral arbitrator appointment": "Provide for joint appointment of an independent arbitrator, with a statutory appointment mechanism if agreement fails.",
    "post-termination competitive restraint": "Remove broad post-termination restrictions; consider narrowly tailored confidentiality protections instead.",
    "extended non-compete": "Review enforceability and remove or narrow the restraint.",
    "acceleration of unearned fees": "Use reciprocal termination rights and proportionate documented exit costs; address refunds for unused services.",
    "discretionary modification of terms": "Require written agreement for material changes, with reasonable notice and an exit right.",
    "unilateral modification": "Require mutual written consent for material amendments.",
    "indefinite unilateral probation extension": "Set a defined maximum probation period and written extension criteria.",
    "payment withholding at sole discretion": "Require timely payment of undisputed amounts and a documented dispute procedure.",
    "termination without notice": "Specify reasonable reciprocal notice and narrowly defined exceptions.",
    "automatic financial recovery on resignation or notice breach": "Limit recovery to lawful, documented and proportionate costs.",
    "liability for other party's negligence": "Allocate liability according to each party's responsibility.",
}

def secondary_types(text, primary):
    types = {primary}
    if re.search(r"\b(?:arbitration|dispute resolution)\b", text, re.I) and re.search(r"\b(?:shall|must|will|referred)\b", text, re.I):
        types.add("Dispute Resolution")
    if re.search(r"\bgoverned by\b[^.]{0,100}\blaws?\b", text, re.I):
        types.add("Governing Law")
    return sorted(types)

def completeness(text, category):
    checks = []
    if category == "Other — Data Protection":
        for label, pattern in [
            ("breach notification procedure", r"breach.{0,100}notif|notif.{0,100}breach"),
            ("sub-processor safeguards", r"sub[- ]?processor"),
            ("cross-border transfer conditions", r"(?:transfer|processing).{0,100}(?:outside|adequacy|jurisdiction|safeguard)"),
            ("retention and deletion", r"\b(?:delet|eras|retention)\w*"),
        ]:
            if not re.search(pattern, text, re.I):
                checks.append(label)
    if category == "Limitation of Liability" and re.search(r"liquidated damages", text, re.I) and re.search(r"not specified|unclear|ambiguous", text, re.I):
        checks.append("clarify whether liquidated damages count toward the liability cap")
    return checks

class DraftAnalyser:
    def __init__(self, models_dir=MODELS):
        self.clf = joblib.load(os.path.join(models_dir, "clause_classifier.joblib"))
        self.reg = joblib.load(os.path.join(models_dir, "risk_regressor.joblib"))
        self.risk_clf = joblib.load(os.path.join(models_dir, "risk_classifier.joblib"))
        rec = joblib.load(os.path.join(models_dir, "recommender.joblib"))
        self.rules, self.bank, self.vec = rec["rules"], rec["bank"], rec["vectorizer"]
        self.bank_X = self.vec.transform(self.bank["clause_text"])

    # ---------------------------------------------------------------- per clause
    def safer_alternative(self, text, ctype):
        idx = np.where(self.bank["clause_type"] == ctype)[0]
        if len(idx) == 0:
            return None, 0.0
        nn = NearestNeighbors(n_neighbors=min(20, len(idx)), metric="cosine").fit(self.bank_X[idx])
        distances, indices = nn.kneighbors(self.vec.transform([text]))
        for distance, index in zip(distances[0], indices[0]):
            similarity = float(1 - distance)
            if similarity < 0.65:
                break
            candidate = self.bank.iloc[idx[index]]["clause_text"]
            if "unilateral arbitrator appointment" in review_flags(text) and not re.search(r"jointly appoint|mutual(?:ly)? agree|appointed by mutual", candidate, re.I):
                continue
            if review_flags(candidate) or flagged_phrases(candidate):
                continue
            features = pd.DataFrame([extract_features(candidate)])[FEATURE_COLUMNS]
            if self.risk_clf.predict(features)[0] != "Low" or self.reg.predict(features)[0] >= 35:
                continue
            if self.clf.predict([candidate])[0] != ctype:
                continue
            return candidate, similarity
        return None, None

    def analyse_clause(self, text):
        proba = self.clf.predict_proba([text])[0]
        order = np.argsort(proba)[::-1]
        ctype, conf = self.clf.classes_[order[0]], float(proba[order[0]])
        ml_type = ctype
        heading = heading_type(text)
        if heading:
            ctype = heading
            conf = float(proba[list(self.clf.classes_).index(ctype)]) if ctype in self.clf.classes_ else 0.0
        elif conf < 0.35:
            ctype = "Uncertain"
        feats = pd.DataFrame([extract_features(text)])[FEATURE_COLUMNS]
        score = float(np.clip(self.reg.predict(feats)[0], 0, 100))
        level = self.risk_clf.predict(feats)[0]
        warnings = review_flags(text)
        telemetry = contextual(text, warnings)
        if ctype == "Governing Law" and ml_type == "Dispute Resolution" and "Dispute Resolution" in secondary_types(text, ctype):
            ctype = ml_type
            conf = float(proba[order[0]])
        ml_score, ml_level = round(score, 1), level
        if warnings:
            score = max(score, max(SEVERITY.get(w, 70) for w in warnings))
            level = "High"
        if telemetry["notice_period_difference"] and ctype == "Termination":
            score = max(score, 45.0 if telemetry["notice_period_difference"] <= 30 else 65.0)
        checks = completeness(text, ctype)
        if checks:
            score = max(score, 45.0)
        score = round(score, 1)
        level = risk_level(score)
        out = {
            "text": text, "clause_type": ctype, "confidence": conf,
            "runner_up": self.clf.classes_[order[1]], "ml_type": ml_type,
            "ml_confidence": float(proba[order[0]]), "heading_type": heading,
            "risk_score": round(score, 1), "risk_level": level,
            "flags": list(dict.fromkeys(flagged_phrases(text) + warnings)),
            "review_flags": warnings, "ml_score": ml_score, "ml_level": ml_level, "features": feats.iloc[0].to_dict(),
            "suggestion": None, "similarity": None,
            "categories": secondary_types(text, ctype), "telemetry": telemetry, "completeness": checks,
            "guidance": list(dict.fromkeys(REVISION_GUIDANCE[w] for w in warnings if w in REVISION_GUIDANCE)),
        }
        if (score >= 50 or level == "High") and ctype in self.clf.classes_:
            out["suggestion"], out["similarity"] = self.safer_alternative(text, ctype)
        return out

    # ---------------------------------------------------------------- whole draft
    def recommend_missing(self, present, top=5):
        present, out = set(present), {}
        for _, r in self.rules.iterrows():
            cons = next(iter(r["consequents"]))
            if r["antecedents"] <= present and cons not in present:
                if cons not in out or r["confidence"] > out[cons][0]:
                    out[cons] = (float(r["confidence"]), " + ".join(sorted(r["antecedents"])))
        return sorted([(c, conf, why) for c, (conf, why) in out.items()], key=lambda x: -x[1])[:top]

    def analyse(self, draft, min_conf=0.35):
        clauses, skipped = [], []
        parts = split_clauses(draft)
        for i, c in enumerate(parts):
            if i == 0 and len(parts) > 1 and not _heading.match(c) and not _obligation.search(c) and re.search(r"\bagreement\b|\bbetween\b|registered office", c, re.I):
                skipped.append({"text": c})
                continue
            r = self.analyse_clause(c)
            # Classification uncertainty is not evidence that a clause is absent.
            substantive = bool(_obligation.search(c) or r["flags"] or heading_type(c) or re.match(r"^\d+(?:\.\d+)*[.)]", c))
            (clauses if substantive or r["confidence"] >= min_conf else skipped).append(r)
        if not clauses:
            return {"clauses": [], "overall_score": 0, "overall_level": "N/A", "missing": []}
        # Cross-clause checks: a cap in one clause may not cover indemnity.
        uncapped = any("uncapped indemnity" in c["review_flags"] or "unlimited liability" in c["review_flags"] for c in clauses)
        if uncapped:
            for c in clauses:
                if c["clause_type"] == "Limitation of Liability":
                    c["completeness"].append("Check whether this cap applies to the separate uncapped obligation and both parties.")
                    c["risk_score"] = max(c["risk_score"], 55.0)
                    c["risk_level"] = risk_level(c["risk_score"])
        scores = [c["risk_score"] for c in clauses]
        # overall: average pulled towards the worst clause (one terrible clause matters)
        overall = round(0.5 * np.mean(scores) + 0.5 * max(scores), 1)
        level = "Low" if overall < 35 else ("Medium" if overall < 60 else "High")
        present = {category for c in clauses for category in c["categories"]}
        return {"clauses": clauses, "skipped": [s["text"] for s in skipped],
                "overall_score": overall, "overall_level": level,
                "present_types": sorted(present), "missing": self.recommend_missing(present),
                "checklist": [label for label in (
                    ["Force Majeure", "Warranty", "Confidentiality", "Limitation of Liability", "Dispute Resolution"]
                    if re.search(r"\b(?:services agreement|statement of work|vendor)\b", draft, re.I) else
                    ["Confidentiality", "Termination", "Other — Leave and Benefits"]
                    if re.search(r"\bemployment agreement\b", draft, re.I) else []
                ) if label not in present]}
