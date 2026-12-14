"""
LawGPT - web app (Streamlit).

Run:  streamlit run app.py
"""
import os
import sys

import pandas as pd
import altair as alt
from io import BytesIO
from pypdf import PdfReader
from docx import Document
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from analyser import DraftAnalyser  # noqa: E402

st.set_page_config(page_title="LawGPT", page_icon="⚖️", layout="wide")
COLOR = {"Low": "#2e7d32", "Medium": "#ef6c00", "High": "#c62828"}
SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_contracts")


@st.cache_resource
def load():
    return DraftAnalyser()


st.title("⚖️ LawGPT")
st.caption("Contract draft analyser built with classical ML (TF-IDF + Logistic Regression, Polynomial "
           "Regression, Random Forest, Apriori/FP-Growth, KNN). Analysis runs on local models without external AI APIs. Not legal advice.")

with st.sidebar:
    st.header("Input")
    samples = sorted(f for f in os.listdir(SAMPLES) if f.endswith(".txt"))
    choice = st.selectbox("Load a sample draft", ["(none)"] + samples)
    upload = st.file_uploader("Upload a contract (TXT, PDF or DOCX)", type=["txt", "pdf", "docx"])

default = ""
if upload is not None:
    try:
        if upload.size > 20 * 1024 * 1024:
            raise ValueError("Please upload a document smaller than 20 MB.")
        raw = upload.getvalue()
        ext = upload.name.rsplit(".", 1)[-1].lower()
        if ext == "pdf":
            reader = PdfReader(BytesIO(raw))
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported.")
            if len(reader.pages) > 200:
                raise ValueError("Please upload a PDF of at most 200 pages.")
            default = "\n\n".join(page.extract_text() or "" for page in reader.pages)
            if not default.strip():
                raise ValueError("No selectable text found. Scanned PDFs require OCR before upload.")
        elif ext == "docx":
            doc = Document(BytesIO(raw))
            default = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
            if doc.tables:
                st.warning("DOCX tables are not included in analysis. Paste relevant table text manually.")
        else:
            default = raw.decode("utf-8-sig", errors="replace")
        if not default.strip():
            raise ValueError("The document contains no readable text.")
    except Exception as exc:
        st.error(f"Unable to read document: {exc}")
        st.stop()
elif choice != "(none)":
    default = open(os.path.join(SAMPLES, choice), encoding="utf-8").read()

draft = st.text_area("Paste your contract draft (separate clauses with blank lines or numbering)",
                     value=default, height=260)

if st.button("Analyse draft", type="primary") and draft.strip():
    if "expected risk:" in draft.lower():
        st.info("Expected-risk test annotations are excluded from clause analysis.")
    rep = load().analyse(draft)
    if not rep["clauses"]:
        st.warning("No clauses found — make sure each clause is a full sentence or paragraph.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall risk", f"{rep['overall_score']}/100", rep["overall_level"], delta_color="off")
    c2.metric("Clauses", len(rep["clauses"]))
    c3.metric("High-risk clauses", sum(c["risk_level"] == "High" for c in rep["clauses"]))
    c4.metric("Review flags", sum(len(c["flags"]) for c in rep["clauses"]))

    summary = pd.DataFrame([{"#": i, "Clause type": c["clause_type"], "Confidence": f"{c['confidence']:.0%}",
                             "Risk score": c["risk_score"], "Risk level": c["risk_level"]}
                            for i, c in enumerate(rep["clauses"], 1)])
    high_count = sum(c["risk_level"] == "High" for c in rep["clauses"])
    if high_count >= 1:
        st.error(f"Priority review: {high_count} high-risk clauses detected. The aggregate score may conceal individual risks.")
    st.caption("Aggregate score combines mean and maximum clause scores. Final clause and overall bands: Low <40, Medium 40 to <70, High ≥70. Rule-based floors and completeness checks are heuristic, not calibrated legal risk probabilities.")
    chart = alt.Chart(summary).mark_bar().encode(
        x=alt.X("#:O", title="Clause number"),
        y=alt.Y("Risk score:Q", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Risk level:N", scale=alt.Scale(domain=list(COLOR), range=list(COLOR.values()))),
        tooltip=["#", "Clause type", "Risk score", "Risk level"]
    ).properties(height=240)
    st.altair_chart(chart, use_container_width=True)

    if rep.get("skipped"):
        st.caption("Skipped (title / party details, not a clause): " + " | ".join(s[:60] + "…" for s in rep["skipped"]))

    st.subheader("Clause-by-clause review")
    for i, c in enumerate(rep["clauses"], 1):
        head = f"{i}. {c['clause_type']} — risk {c['risk_score']} ({c['risk_level']})"
        with st.expander(head, expanded=c["risk_level"] == "High"):
            st.write(f"**{c['risk_level']} risk** · {c['clause_type']}")
            st.caption(f"ML classification: {c['ml_type']} ({c['ml_confidence']:.0%}); runner-up: {c['runner_up']}.")
            if c.get("heading_type"):
                st.caption("Final category assisted by the explicit clause heading.")
            st.write(f"Original ML score: {c['ml_score']}/100 (trained RF tier: {c['ml_level']}) · Final risk: {c['risk_score']}/100 ({c['risk_level']})")
            if c.get("review_flags"):
                st.caption("Rule-based review triggers: " + ", ".join(c["review_flags"]))
            st.caption("Recognised categories: " + ", ".join(c.get("categories", [c["clause_type"]])))
            st.write(c["text"])
            for check in c.get("completeness", []):
                st.warning("Review completeness: " + check)
            for guidance in c.get("guidance", []):
                st.info("Revision guidance (not replacement legal text): " + guidance)
            if c["flags"]:
                st.error("One-sided wording: " + ", ".join(f"“{f}”" for f in c["flags"]))
            if c["suggestion"]:
                st.info(f"**Candidate alternative — review before use** (screened example from the bank, "
                        f"similarity {c['similarity']:.2f}):\n\n{c['suggestion']}")
            elif c["risk_level"] == "High" or c["risk_score"] >= 50:
                st.warning("No sufficiently relevant screened alternative found. Seek a tailored revision.")
            telemetry = c.get("review_telemetry", {})
            st.caption(f"Additional review telemetry (not trained model inputs): all durations in months = {telemetry.get('duration_months_all', [])}; maximum duration = {telemetry.get('maximum_duration_months', 0)} months; largest stated rupee amount = INR {telemetry.get('largest_rupee_amount', 0):,}.")
            st.caption("Legacy features used by the trained risk model: " +
                       ", ".join(f"{k}={v:g}" for k, v in c["features"].items()))

    st.subheader("Clauses you may be missing")
    if rep.get("checklist"):
        st.caption("Contract-type checklist (heuristic, not association-rule confidence): " + ", ".join(rep["checklist"]))
    if rep["missing"]:
        st.table(pd.DataFrame([{"Suggested clause": m, "Rule confidence": f"{conf:.0%}", "Because draft has": why}
                               for m, conf, why in rep["missing"]]))
    else:
        st.success("No additional clause suggested by the learned association rules.")
