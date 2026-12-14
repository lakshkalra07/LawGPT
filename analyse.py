"""
LawGPT - command line draft analyser.

Usage:
    python analyse.py sample_contracts/service_agreement_risky.txt
"""
import sys
import os
import textwrap

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from analyser import DraftAnalyser  # noqa: E402

ICON = {"Low": "[LOW ]", "Medium": "[MED ]", "High": "[HIGH]"}


def main(path):
    draft = open(path, encoding="utf-8").read()
    rep = DraftAnalyser().analyse(draft)
    w = textwrap.TextWrapper(width=96, initial_indent="    ", subsequent_indent="    ")

    print("=" * 100)
    print(f" LawGPT  |  {os.path.basename(path)}")
    print(f" Overall risk: {rep['overall_score']}/100  ({rep['overall_level']})   |   clauses found: {len(rep['clauses'])}")
    print("=" * 100)
    for s in rep.get("skipped", []):
        print(f" (skipped, not a clause: {s[:80]}...)")
    for i, c in enumerate(rep["clauses"], 1):
        print(f"\n{i:>2}. {c['clause_type']}  ({c['confidence']:.0%} sure)   "
              f"{ICON[c['risk_level']]}  risk score {c['risk_score']}")
        print(w.fill(c["text"][:400] + ("..." if len(c["text"]) > 400 else "")))
        if c["flags"]:
            print(f"    ! one-sided wording: {', '.join(repr(f) for f in c['flags'])}")
        if c["suggestion"]:
            print(f"    > safer alternative from clause bank (similarity {c['similarity']:.2f}):")
            print(w.fill(c["suggestion"]))
    print("\n" + "-" * 100)
    if rep["missing"]:
        print(" Clauses you may be missing (association rules):")
        for ctype, conf, why in rep["missing"]:
            print(f"   + {ctype:25s} {conf:.0%} of contracts with {why} include it")
    else:
        print(" No commonly co-occurring clause appears to be missing.")
    print("-" * 100)
    print(" Draft analysis only - not legal advice.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
