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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


def split_clauses(text):
    """Split a draft into clauses using numbered headings / blank lines.
    Short heading-only lines (e.g. '4. TERMINATION') are merged into the next paragraph."""
    text = text.replace("\r", "")
    parts = re.split(r"\n\s*\n|\n(?=\s*(?:\d+(?:\.\d+)*[.)]|Clause\s+\d+|Article\s+\d+)\s)", text, flags=re.I)
    parts = [re.sub(r"\s+", " ", p).strip() for p in parts if p and p.strip()]
    clauses, carry = [], ""
    for p in parts:
        if len(p.split()) < 6:          # heading -> attach to the next block
            carry = (carry + " " + p).strip()
            continue
        clauses.append((carry + " " + p).strip() if carry else p)
        carry = ""
    return clauses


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
        nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(self.bank_X[idx])
        d, i = nn.kneighbors(self.vec.transform([text]))
        return self.bank.iloc[idx[i[0, 0]]]["clause_text"], float(1 - d[0, 0])

    def analyse_clause(self, text):
        proba = self.clf.predict_proba([text])[0]
        order = np.argsort(proba)[::-1]
        ctype, conf = self.clf.classes_[order[0]], float(proba[order[0]])
        feats = pd.DataFrame([extract_features(text)])[FEATURE_COLUMNS]
        score = float(np.clip(self.reg.predict(feats)[0], 0, 100))
        level = self.risk_clf.predict(feats)[0]
        out = {
            "text": text, "clause_type": ctype, "confidence": conf,
            "runner_up": self.clf.classes_[order[1]],
            "risk_score": round(score, 1), "risk_level": level,
            "flags": flagged_phrases(text), "features": feats.iloc[0].to_dict(),
            "suggestion": None, "similarity": None,
        }
        if score >= 50 or level == "High":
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
        for c in split_clauses(draft):
            r = self.analyse_clause(c)
            # title blocks / party details / recitals: the classifier is unsure -> not a clause
            (clauses if r["confidence"] >= min_conf else skipped).append(r)
        if not clauses:
            return {"clauses": [], "overall_score": 0, "overall_level": "N/A", "missing": []}
        scores = [c["risk_score"] for c in clauses]
        # overall: average pulled towards the worst clause (one terrible clause matters)
        overall = round(0.5 * np.mean(scores) + 0.5 * max(scores), 1)
        level = "Low" if overall < 35 else ("Medium" if overall < 60 else "High")
        present = {c["clause_type"] for c in clauses}
        return {"clauses": clauses, "skipped": [s["text"] for s in skipped],
                "overall_score": overall, "overall_level": level,
                "present_types": sorted(present), "missing": self.recommend_missing(present)}
