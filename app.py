"""
LawGPT - web app (Streamlit).

Run:  streamlit run app.py
"""
import os
import sys

import pandas as pd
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
           "Regression, Random Forest, Apriori/FP-Growth, KNN). Runs fully offline. Not legal advice.")

with st.sidebar:
    st.header("Input")
    samples = sorted(f for f in os.listdir(SAMPLES) if f.endswith(".txt"))
    choice = st.selectbox("Load a sample draft", ["(none)"] + samples)
    upload = st.file_uploader("…or upload a .txt draft", type=["txt"])

default = ""
if upload is not None:
    default = upload.read().decode("utf-8", errors="ignore")
elif choice != "(none)":
    default = open(os.path.join(SAMPLES, choice), encoding="utf-8").read()

draft = st.text_area("Paste your contract draft (separate clauses with blank lines or numbering)",
                     value=default, height=260)

if st.button("Analyse draft", type="primary") and draft.strip():
    rep = load().analyse(draft)
    if not rep["clauses"]:
        st.warning("No clauses found — make sure each clause is a full sentence or paragraph.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall risk", f"{rep['overall_score']}/100", rep["overall_level"], delta_color="off")
    c2.metric("Clauses", len(rep["clauses"]))
    c3.metric("High-risk clauses", sum(c["risk_level"] == "High" for c in rep["clauses"]))
    c4.metric("One-sided phrases", sum(len(c["flags"]) for c in rep["clauses"]))

    summary = pd.DataFrame([{"#": i, "Clause type": c["clause_type"], "Confidence": f"{c['confidence']:.0%}",
                             "Risk score": c["risk_score"], "Risk level": c["risk_level"]}
                            for i, c in enumerate(rep["clauses"], 1)])
    st.bar_chart(summary.set_index("#")["Risk score"], height=200)

    if rep.get("skipped"):
        st.caption("Skipped (title / party details, not a clause): " + " | ".join(s[:60] + "…" for s in rep["skipped"]))

    st.subheader("Clause-by-clause review")
    for i, c in enumerate(rep["clauses"], 1):
        head = f"{i}. {c['clause_type']} — risk {c['risk_score']} ({c['risk_level']})"
        with st.expander(head, expanded=c["risk_level"] == "High"):
            st.markdown(f"<span style='color:{COLOR[c['risk_level']]};font-weight:600'>{c['risk_level']} risk"
                        f"</span> · classified as **{c['clause_type']}** with {c['confidence']:.0%} confidence "
                        f"(runner-up: {c['runner_up']})", unsafe_allow_html=True)
            st.write(c["text"])
            if c["flags"]:
                st.error("One-sided wording: " + ", ".join(f"“{f}”" for f in c["flags"]))
            if c["suggestion"]:
                st.info(f"**Safer alternative** (most similar low-risk clause in the bank, "
                        f"similarity {c['similarity']:.2f}):\n\n{c['suggestion']}")
            st.caption("Features used by the risk model: " +
                       ", ".join(f"{k}={v:g}" for k, v in c["features"].items()))

    st.subheader("Clauses you may be missing")
    if rep["missing"]:
        st.table(pd.DataFrame([{"Suggested clause": m, "Rule confidence": f"{conf:.0%}", "Because draft has": why}
                               for m, conf, why in rep["missing"]]))
    else:
        st.success("No commonly co-occurring clause appears to be missing.")
