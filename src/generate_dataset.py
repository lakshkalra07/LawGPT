"""
"""
import os
import re
import random
import numpy as np
import pandas as pd

from features import extract_features, parse_amount

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_CONTRACTS = 900
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CITIES = ["New Delhi", "Mumbai", "Chandigarh", "Bengaluru", "Pune", "Hyderabad", "Chennai", "Kolkata"]
STATES = ["Delhi", "Maharashtra", "Punjab", "Karnataka", "Haryana", "Telangana", "Tamil Nadu"]


def inr(n):
    """Indian digit grouping: 500000 -> 5,00,000"""
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


NUM_WORDS = {7: "seven", 10: "ten", 14: "fourteen", 15: "fifteen", 30: "thirty", 45: "forty-five",
             60: "sixty", 90: "ninety", 3: "three", 6: "six", 12: "twelve", 18: "eighteen",
             24: "twenty-four", 36: "thirty-six", 2: "two", 5: "five", 1: "one"}


def words(n):
    w = NUM_WORDS.get(n)
    return f"{w} ({n})" if w and random.random() < 0.6 else str(n)


# --------------------------------------------------------------------------
# Clause templates. {A} = stronger party, {B} = weaker party.
# Each type has: base templates, risky add-ons (contain a ONE_SIDED phrase),
# safe add-ons (contain mutual / cap language).
# --------------------------------------------------------------------------
T = {}

T["Termination"] = dict(
    base=[
        "Either party may terminate this Agreement by giving {days} days written notice to the other party.",
        "{A} may terminate this Agreement upon {days} days notice if {B} commits a material breach and fails to cure such breach within the notice period.",
        "This Agreement shall remain in force for a period of {dur} months unless terminated earlier in accordance with this clause. Upon termination, {B} shall cease all use of the services.",
        "In the event of termination for convenience, the terminating party shall provide {days} days prior written notice and shall settle all undisputed dues up to the date of termination.",
        "On expiry or termination of this Agreement, {B} shall return all property, documents and materials belonging to {A} within {days} days.",
    ],
    risky=[
        "{A} may terminate this Agreement at any time without cause and without prior notice.",
        "Upon termination by {A}, {B} shall not be entitled to any compensation for loss of profits or investment.",
        "Any advance paid by {B} shall be non-refundable on termination for any reason.",
        "{B} shall pay a termination fee of INR {amt} if it terminates before the end of the lock-in period.",
    ],
    safe=[
        "Termination shall not affect the accrued rights and obligations of both parties.",
        "Each party shall be given a reasonable opportunity to cure a breach before termination.",
    ],
)

T["Confidentiality"] = dict(
    base=[
        "{B} shall keep confidential all Confidential Information disclosed by {A} and shall not disclose the same to any third party without prior written consent.",
        "The receiving party shall use the Confidential Information solely for the purpose of this Agreement and shall protect it with at least a reasonable degree of care.",
        "The obligations of confidentiality shall survive for a period of {dur} months after termination of this Agreement.",
        "Confidential Information shall not include information that is publicly available, already known to the receiving party, or required to be disclosed by law or order of a court.",
        "{B} shall ensure that its employees and agents who have access to trade secrets and business information are bound by written non-disclosure obligations.",
    ],
    risky=[
        "The obligations of {B} under this clause shall continue in perpetuity.",
        "Any breach shall entitle {A} to liquidated damages of INR {amt}, which {B} irrevocably agrees to pay.",
        "{A} may at its sole discretion determine what constitutes Confidential Information.",
    ],
    safe=[
        "These obligations shall apply mutually to information exchanged by both parties.",
        "Each party shall promptly notify the other of any unauthorised disclosure.",
    ],
)

T["Indemnification"] = dict(
    base=[
        "{B} shall indemnify and hold harmless {A} and its officers from and against all claims, losses, damages and expenses arising out of any breach of this Agreement by {B}.",
        "The indemnifying party shall defend, indemnify and hold harmless the indemnified party against third party claims for bodily injury, property damage or infringement.",
        "{B} shall reimburse {A} for all reasonable legal fees and costs incurred in enforcing its rights under this indemnity.",
        "The indemnified party shall give prompt written notice of any claim and allow the indemnifying party to control the defence and settlement of such claim.",
    ],
    risky=[
        "This indemnity shall apply regardless of fault or negligence on the part of {A}.",
        "{B} shall have unlimited liability under this indemnity.",
        "{B} shall indemnify {A} without any limitation as to amount or time.",
    ],
    safe=[
        "Each party shall indemnify the other for losses caused by its own negligence or wilful misconduct.",
        "The total amount payable under this indemnity shall not exceed INR {amt}.",
    ],
)

T["Payment"] = dict(
    base=[
        "{B} shall pay {A} a fee of INR {amt} per month within {days} days of receipt of a valid invoice.",
        "All payments under this Agreement shall be made by bank transfer in Indian Rupees and shall be exclusive of GST, which shall be charged at the applicable rate.",
        "Delayed payments shall carry interest at the rate of {pct} percent per annum from the due date until the date of actual payment.",
        "{A} shall raise invoices on a monthly basis and {B} shall clear the undisputed amount within {days} days.",
        "The consideration payable under this Agreement is INR {amt}, payable in {n} equal instalments as per the payment schedule.",
    ],
    risky=[
        "{A} may revise the fees at its sole discretion and without prior notice.",
        "All amounts paid are non-refundable under any circumstances.",
        "{B} irrevocably authorises {A} to deduct any amount claimed by {A} from future payments.",
    ],
    safe=[
        "Any disputed invoice shall be resolved mutually in good faith within {days} days.",
        "Either party may request reconciliation of accounts once every quarter.",
    ],
)

T["Limitation of Liability"] = dict(
    base=[
        "In no event shall either party be liable for any indirect, incidental, special or consequential damages, including loss of profit or goodwill.",
        "The liability of {A} for any claim arising under this Agreement shall be limited to direct damages actually suffered.",
        "Nothing in this Agreement shall limit liability for death or personal injury caused by negligence, or for fraud.",
        "The limitations in this clause shall apply whether the claim arises in contract, tort, negligence or otherwise.",
    ],
    risky=[
        "{B} shall have unlimited liability for all losses suffered by {A}, while {A} shall have no liability of any kind.",
        "{B} waives all rights to claim damages from {A} for any reason whatsoever.",
        "This exclusion shall apply regardless of fault on the part of {A}.",
    ],
    safe=[
        "The maximum aggregate liability of each party shall not exceed the fees paid in the preceding {dur} months.",
        "The total liability of either party shall be capped at INR {amt}.",
    ],
)

T["Governing Law"] = dict(
    base=[
        "This Agreement shall be governed by and construed in accordance with the laws of India.",
        "Subject to the dispute resolution clause, the courts at {city} shall have exclusive jurisdiction over all matters arising out of this Agreement.",
        "This Agreement and any non-contractual obligations arising from it shall be governed by the laws of the Republic of India and the State of {state}.",
        "The parties submit to the exclusive jurisdiction of the competent courts located in {city}.",
    ],
    risky=[
        "{A} may at its sole discretion choose the forum, and {B} irrevocably submits to such forum.",
        "{B} waives all rights to object to the venue or jurisdiction chosen by {A}.",
    ],
    safe=[
        "Both parties agree that the chosen jurisdiction is convenient and neutral.",
    ],
)

T["Dispute Resolution"] = dict(
    base=[
        "Any dispute arising out of this Agreement shall be referred to arbitration under the Arbitration and Conciliation Act, 1996 by a sole arbitrator.",
        "The seat and venue of arbitration shall be {city} and the proceedings shall be conducted in English.",
        "The parties shall first attempt to resolve any dispute amicably through negotiation within {days} days before initiating arbitration.",
        "If the dispute is not resolved through mediation within {days} days, either party may refer it to arbitration in accordance with the rules of the Indian Council of Arbitration.",
        "The arbitral award shall be in writing and the costs of arbitration shall be borne as directed by the arbitrator.",
    ],
    risky=[
        "The sole arbitrator shall be appointed by {A} at its sole discretion.",
        "The decision of {A} on any dispute shall be final and binding on the parties and {B} waives all rights to appeal.",
    ],
    safe=[
        "The arbitrator shall be appointed mutually by both parties.",
        "Each party shall bear its own costs of arbitration.",
    ],
)

T["Non-Compete"] = dict(
    base=[
        "During the term of this Agreement and for {dur} months thereafter, {B} shall not engage in any business that competes with the business of {A} within {city}.",
        "{B} shall not solicit or attempt to solicit any employee, customer or supplier of {A} for a period of {dur} months after termination.",
        "{B} shall not, directly or indirectly, own, manage or be employed by any competitor of {A} during the restricted period.",
        "The restrictions in this clause are reasonable and necessary to protect the goodwill and trade secrets of {A}.",
    ],
    risky=[
        "This restriction shall apply worldwide and in perpetuity.",
        "In case of breach, {B} shall pay liquidated damages of INR {amt} and shall not be entitled to any compensation for the restriction.",
        "{A} may extend the restricted period at its sole discretion.",
    ],
    safe=[
        "The restriction shall be limited to the territory of {city} and to directly competing products only.",
        "{A} shall pay {B} reasonable compensation of INR {amt} for the restricted period, mutually agreed in writing.",
    ],
)

T["Intellectual Property"] = dict(
    base=[
        "All intellectual property rights, including copyright, patents, trademarks and designs, created by {B} in the course of this Agreement shall vest in {A}.",
        "Each party shall retain ownership of its pre-existing intellectual property and nothing in this Agreement shall transfer such rights.",
        "{A} grants {B} a non-exclusive, non-transferable licence to use the software solely for its internal business purposes during the term.",
        "{B} shall not reverse engineer, decompile or modify the software, source code or documentation provided by {A}.",
        "{B} shall execute all documents necessary to perfect the assignment of copyright and patents in favour of {A}.",
    ],
    risky=[
        "{B} irrevocably assigns all present and future rights, including moral rights, to {A} in perpetuity.",
        "{B} shall not be entitled to any compensation or royalty for any work created.",
        "{A} may use, modify and sub-license the deliverables at its sole discretion.",
    ],
    safe=[
        "Each party shall retain rights in jointly developed work as mutually agreed in writing.",
        "{B} shall receive a royalty of {pct} percent on commercial exploitation of the work.",
    ],
)

T["Force Majeure"] = dict(
    base=[
        "Neither party shall be liable for failure or delay in performance caused by events beyond its reasonable control, including acts of God, flood, earthquake, epidemic, war, riot or government action.",
        "The affected party shall notify the other party of the force majeure event within {days} days of its occurrence.",
        "If a force majeure event continues for more than {days} days, either party may terminate this Agreement by written notice.",
        "Obligations to make payment of money due shall not be excused by a force majeure event.",
    ],
    risky=[
        "{A} may at its sole discretion declare a force majeure event and suspend performance without prior notice.",
        "Fees paid for the suspended period shall be non-refundable.",
    ],
    safe=[
        "Both parties shall use reasonable efforts to mitigate the effects of the force majeure event.",
        "The parties shall mutually agree on a revised schedule once the event ceases.",
    ],
)

# Extra base templates: plain-English and alternatively worded versions, so the
# vocabulary of each clause type is wider and overlaps with other types.
EXTRA = {
    "Termination": [
        "This contract can be ended by {A} if {B} breaks any of its promises and does not fix the problem within {days} days.",
        "{B} may end the engagement after the initial term by informing {A} in writing at least {days} days in advance.",
        "The Agreement shall automatically come to an end on completion of the project or on insolvency of either party.",
        "If {B} becomes bankrupt or enters into liquidation, {A} may end this Agreement with immediate effect.",
    ],
    "Confidentiality": [
        "{B} must not share any business secrets, customer lists or pricing of {A} with anyone outside the organisation.",
        "All data, know-how and documents received during the engagement shall be treated as secret and protected from leakage.",
        "{B} shall not make copies of any proprietary data except as strictly needed to perform the services.",
    ],
    "Indemnification": [
        "{B} agrees to compensate {A} for any loss, penalty or legal cost that {A} suffers because of the acts of {B}.",
        "{B} shall make good all losses arising from any claim by a third party relating to the services or products supplied.",
        "Where a government authority imposes a penalty due to non-compliance by {B}, {B} shall reimburse the full amount to {A}.",
    ],
    "Payment": [
        "{B} must pay the monthly rent of INR {amt} on or before the {n}th day of every calendar month.",
        "The price includes all costs of packing and delivery; taxes shall be borne by {B}.",
        "A security deposit of INR {amt} shall be paid at signing and returned without interest at the end of the term.",
        "Salary of INR {amt} per annum shall be paid in monthly instalments after deduction of tax at source.",
    ],
    "Limitation of Liability": [
        "{A} will not be responsible for any loss of data, business interruption or lost profits, however caused.",
        "Neither party shall be responsible for losses that were not reasonably foreseeable at the time of signing.",
        "Any claim for damages must be brought within {dur} months of the event giving rise to the claim.",
    ],
    "Governing Law": [
        "Indian law applies to this contract and to any question about its meaning.",
        "Only the civil courts at {city} shall have the power to hear matters under this contract.",
        "This Agreement shall be interpreted in accordance with the Indian Contract Act, 1872 and other applicable laws.",
    ],
    "Dispute Resolution": [
        "Any disagreement between the parties shall first be discussed by their senior management before any legal action is taken.",
        "If the parties cannot settle a dispute, it shall be decided by a panel of three arbitrators, one appointed by each side.",
        "Pending resolution of a dispute, the parties shall continue to perform their obligations under the contract.",
    ],
    "Non-Compete": [
        "The Employee shall not join any competitor or start a similar business for {dur} months after leaving.",
        "{B} shall not work for, advise or invest in any rival company in {city} during the restricted period.",
        "{B} agrees not to poach staff or clients of {A} during the term and for {dur} months after exit.",
    ],
    "Intellectual Property": [
        "Everything {B} designs, writes or invents while working for {A} belongs to {A}.",
        "{B} shall not use the trademarks, logos or brand name of {A} without written permission.",
        "Any source code, reports and designs delivered under this contract shall be the property of {A} on full payment.",
    ],
    "Force Majeure": [
        "Neither party will be held responsible for delays caused by floods, fire, pandemics, lockdowns, strikes or war.",
        "Performance shall be suspended for so long as the event preventing performance continues.",
        "A lockdown or a natural disaster that stops the work shall not be treated as a breach of contract.",
    ],
}
for _k, _v in EXTRA.items():
    T[_k]["base"] += _v

CLAUSE_TYPES = list(T.keys())

# Related clause types: real clauses often contain a sentence that "belongs" to a neighbour type
RELATED = {
    "Termination": ["Confidentiality", "Payment"], "Confidentiality": ["Intellectual Property", "Termination"],
    "Indemnification": ["Limitation of Liability"], "Limitation of Liability": ["Indemnification", "Force Majeure"],
    "Governing Law": ["Dispute Resolution"], "Dispute Resolution": ["Governing Law"],
    "Non-Compete": ["Confidentiality", "Termination"], "Intellectual Property": ["Confidentiality"],
    "Force Majeure": ["Termination", "Limitation of Liability"], "Payment": ["Termination", "Indemnification"],
}
BOILERPLATE_PREFIX = ["Notwithstanding anything to the contrary contained in this Agreement, ",
                      "Subject to applicable law, ", "Except as otherwise provided herein, ",
                      "For the avoidance of doubt, ", "Without prejudice to any other remedy, "]
GENERIC = ["The parties shall act in good faith in performing this clause.",
           "This clause shall survive the expiry of this Agreement.",
           "Any notice under this clause shall be sent by email and registered post.",
           "Words in the singular include the plural and vice versa."]

SYNONYMS = {
    "this Agreement": ["this Agreement", "this Agreement", "the Agreement", "this Contract", "these presents"],
    "written notice": ["written notice", "notice in writing", "prior intimation in writing"],
    "third party": ["third party", "outside person", "third-party entity"],
    "Confidential Information": ["Confidential Information", "proprietary information", "confidential data"],
    "dispute": ["dispute", "difference", "controversy"],
    "competitor": ["competitor", "rival business", "competing entity"],
    "employees": ["employees", "staff", "personnel"],
    "losses": ["losses", "liabilities", "costs"],
    "material breach": ["material breach", "serious default", "substantial violation"],
    "reasonable": ["reasonable", "commercially reasonable", "appropriate"],
}

# Which parties appear in which contract type, and how likely each clause is.
CONTRACT_TYPES = {
    "Employment Agreement": (("the Company", "the Employee"),
        {"Termination": .97, "Confidentiality": .92, "Payment": .95, "Non-Compete": .75,
         "Intellectual Property": .70, "Governing Law": .80, "Dispute Resolution": .45,
         "Indemnification": .15, "Limitation of Liability": .10, "Force Majeure": .10}),
    "Non-Disclosure Agreement": (("the Disclosing Party", "the Receiving Party"),
        {"Confidentiality": 1.0, "Governing Law": .85, "Termination": .55, "Dispute Resolution": .50,
         "Indemnification": .30, "Non-Compete": .20, "Intellectual Property": .35,
         "Payment": .02, "Limitation of Liability": .15, "Force Majeure": .05}),
    "Service Agreement": (("the Client", "the Service Provider"),
        {"Payment": .98, "Termination": .92, "Confidentiality": .75, "Indemnification": .70,
         "Limitation of Liability": .55, "Governing Law": .90, "Dispute Resolution": .80,
         "Force Majeure": .65, "Intellectual Property": .50, "Non-Compete": .10}),
    "Software License Agreement": (("the Licensor", "the Licensee"),
        {"Intellectual Property": .98, "Payment": .90, "Limitation of Liability": .80,
         "Indemnification": .60, "Confidentiality": .70, "Termination": .85,
         "Governing Law": .90, "Dispute Resolution": .60, "Force Majeure": .40, "Non-Compete": .05}),
    "Commercial Lease Agreement": (("the Lessor", "the Lessee"),
        {"Payment": .99, "Termination": .95, "Force Majeure": .55, "Indemnification": .65,
         "Governing Law": .80, "Dispute Resolution": .65, "Limitation of Liability": .30,
         "Confidentiality": .10, "Non-Compete": .05, "Intellectual Property": .02}),
    "Vendor Supply Agreement": (("the Buyer", "the Supplier"),
        {"Payment": .97, "Termination": .88, "Indemnification": .75, "Limitation of Liability": .60,
         "Force Majeure": .80, "Governing Law": .90, "Dispute Resolution": .75,
         "Confidentiality": .55, "Intellectual Property": .20, "Non-Compete": .15}),
}


def fill(tpl, A, B):
    return tpl.format(
        A=A, B=B,
        days=words(random.choice([7, 10, 14, 15, 30, 30, 45, 60, 90])),
        dur=words(random.choice([3, 6, 12, 12, 18, 24, 36])),
        amt=inr(random.choice([25000, 50000, 100000, 250000, 500000, 1000000, 2500000, 5000000])),
        pct=random.choice([9, 12, 15, 18, 24]),
        n=random.choice([2, 3, 4, 6, 12]),
        city=random.choice(CITIES),
        state=random.choice(STATES),
    )


def build_clause(ctype, A, B, risk_bias):
    spec = T[ctype]
    parts = random.sample(spec["base"], k=random.choice([1, 1, 2, 2, 3]))
    n_risky = np.random.binomial(min(3, len(spec["risky"])), risk_bias)
    n_safe = np.random.binomial(len(spec["safe"]), 1 - risk_bias)
    parts += random.sample(spec["risky"], k=n_risky)
    parts += random.sample(spec["safe"], k=n_safe)
    if random.random() < 0.35:                        # borrowed sentence from a related type
        parts.append(random.choice(T[random.choice(RELATED[ctype])]["base"]))
    if random.random() < 0.25:
        parts.append(random.choice(GENERIC))
    random.shuffle(parts)
    text = " ".join(fill(p, A, B) for p in parts)
    for k, alts in SYNONYMS.items():                   # paraphrase (whole words only)
        if k in text and random.random() < 0.5:
            text = re.sub(rf"\b{re.escape(k)}\b", random.choice(alts), text)
    # capitalise the first letter of every sentence ("the Supplier shall..." -> "The Supplier shall...")
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    if random.random() < 0.25:
        first, rest = (text.split(" ", 1) + [""])[:2]
        if first in {"The", "Either", "Each", "Neither", "All", "Any", "This", "In", "If", "On", "Upon",
                     "During", "Nothing", "Everything", "Only", "Where", "Pending", "Obligations", "Delayed"}:
            first = first.lower()
        text = random.choice(BOILERPLATE_PREFIX) + first + " " + rest
    return text


def true_risk_score(f):
    """Ground-truth scoring rule (unknown to the models - they must learn it)."""
    s = (22
         + 10 * f["one_sided_count"]
         + 2.2 * f["one_sided_count"] ** 2          # risk escalates non-linearly
         - 11 * f["is_mutual"]
         - 9 * f["has_cap"]
         + 0.35 * f["duration_months"]
         + 2.5 * f["log_penalty"]
         + (12 if 0 < f["days_period"] < 15 else 0)  # very short notice
         + 0.08 * f["word_count"])
    s += np.random.normal(0, 4.5)
    return float(np.clip(s, 0, 100))


def risk_label(score):
    lvl = "Low" if score < 35 else ("Medium" if score < 60 else "High")
    if random.random() < 0.04:  # label noise: lawyers disagree too
        lvl = random.choice(["Low", "Medium", "High"])
    return lvl


def generate_clean():
    rows = []
    for cid in range(1, N_CONTRACTS + 1):
        ctype = random.choice(list(CONTRACT_TYPES))
        (A, B), probs = CONTRACT_TYPES[ctype]
        chosen = [c for c, p in probs.items() if random.random() < p]
        # realistic co-occurrence: indemnity usually comes with a liability cap
        if "Indemnification" in chosen and "Limitation of Liability" not in chosen and random.random() < .7:
            chosen.append("Limitation of Liability")
        if "Dispute Resolution" in chosen and "Governing Law" not in chosen and random.random() < .8:
            chosen.append("Governing Law")
        if "Non-Compete" in chosen and "Confidentiality" not in chosen and random.random() < .8:
            chosen.append("Confidentiality")
        if len(chosen) < 2:
            chosen += random.sample([c for c in CLAUSE_TYPES if c not in chosen], 2)
        # some drafts are written by aggressive counsel, some by balanced counsel
        bias = float(np.clip(np.random.beta(2, 3.2), 0.02, 0.95))
        year = random.randint(2015, 2026)
        date = pd.Timestamp(year=year, month=random.randint(1, 12), day=random.randint(1, 28))
        for i, cl in enumerate(chosen, 1):
            text = build_clause(cl, A, B, bias)
            f = extract_features(text)
            score = true_risk_score(f)
            rows.append(dict(
                contract_id=f"CTR-{cid:04d}", contract_type=ctype, date_signed=date,
                clause_no=i, clause_text=text,
                # ~2.5% annotator mistakes: filed under a neighbouring clause type
                clause_type=random.choice(RELATED[cl]) if random.random() < 0.025 else cl,
                days_period=f["days_period"], penalty=parse_amount(text),
                duration_months=f["duration_months"],
                word_count=f["word_count"],
                risk_score=round(score, 1), risk_level=risk_label(score),
            ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Dirt injection
# --------------------------------------------------------------------------
LABEL_VARIANTS = {
    "Termination": ["termination", "TERMINATION", "Termination ", "Termnation"],
    "Confidentiality": ["confidentiality", "Confidentiallity", "CONFIDENTIALITY", "NDA/Confidentiality"],
    "Indemnification": ["Indemnity", "indemnification", "Indemnification "],
    "Payment": ["payment", "Payment Terms", "PAYMENT"],
    "Limitation of Liability": ["Limitation Of Liability", "LoL", "limitation of liability", "Liability Cap"],
    "Governing Law": ["Governing-Law", "governing law", "Jurisdiction"],
    "Dispute Resolution": ["dispute resolution", "Arbitration", "Dispute  Resolution"],
    "Non-Compete": ["Non Compete", "non-compete", "Noncompete"],
    "Intellectual Property": ["IP", "Intellectual property", "IPR"],
    "Force Majeure": ["force majeure", "Force-Majeure", "FORCE MAJEURE"],
}
RISK_VARIANTS = {"Low": ["low", "LOW", "L", " Low"], "Medium": ["Med", "medium", "MEDIUM", "M"],
                 "High": ["high", "HIGH", "H", "High "]}
JUNK = ["<p>{}</p>", "{}\n\nPage {} of 12", "   {}   ", "{}<br/>", "\t{}", "{} [Scanned copy - illegible portion]",
        "{}  \n  "]
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%B %d, %Y", "%d.%m.%y"]


def messy_days(d):
    if d == 0:
        return random.choice(["", "N/A", "-", "0"])
    r = random.random()
    if r < .4:
        return f"{d} days"
    if r < .55:
        return f"{words(d)} days"
    if r < .65 and d % 30 == 0:
        return f"{d // 30} month" + ("s" if d > 30 else "")
    return str(d)


def messy_amount(a):
    if a == 0:
        return random.choice(["", "nil", "NA", "0"])
    r = random.random()
    if r < .3:
        return f"Rs. {inr(a)}"
    if r < .5:
        return f"INR {a}"
    if r < .6 and a % 100000 == 0:
        return f"{a // 100000} lakh"
    if r < .7:
        return f"₹{inr(a)}"
    return str(a)


def dirty(df):
    df = df.copy()
    n = len(df)
    rng = np.random.default_rng(SEED)

    df["date_signed"] = [d.strftime(random.choice(DATE_FORMATS)) for d in df["date_signed"]]
    df["days_period"] = [messy_days(int(d)) for d in df["days_period"]]
    df["penalty"] = [messy_amount(int(a)) for a in df["penalty"]]
    df = df.rename(columns={"days_period": "notice_or_payment_period", "penalty": "penalty_amount",
                            "duration_months": "Duration (months)", "word_count": "No. of Words"})

    idx = rng.choice(n, int(.18 * n), replace=False)
    df.loc[idx, "clause_type"] = [random.choice(LABEL_VARIANTS[v]) for v in df.loc[idx, "clause_type"]]
    idx = rng.choice(n, int(.15 * n), replace=False)
    df.loc[idx, "risk_level"] = [random.choice(RISK_VARIANTS[v]) for v in df.loc[idx, "risk_level"]]
    idx = rng.choice(n, int(.12 * n), replace=False)
    df.loc[idx, "clause_text"] = [random.choice(JUNK).format(t, random.randint(1, 12)) for t in df.loc[idx, "clause_text"]]

    # missing values
    df.loc[rng.choice(n, int(.02 * n), replace=False), "clause_text"] = np.nan
    df.loc[rng.choice(n, int(.04 * n), replace=False), "risk_level"] = np.nan
    df.loc[rng.choice(n, int(.03 * n), replace=False), "risk_score"] = np.nan
    df.loc[rng.choice(n, int(.06 * n), replace=False), "No. of Words"] = np.nan
    df.loc[rng.choice(n, int(.02 * n), replace=False), "contract_type"] = np.nan

    # impossible outliers (data-entry errors)
    df.loc[rng.choice(n, 12, replace=False), "risk_score"] = rng.choice([999, -5, 150, 1000, -1], 12)
    df.loc[rng.choice(n, 6, replace=False), "No. of Words"] = 99999

    # duplicates + shuffle + a useless column
    dups = df.sample(int(.035 * n), random_state=SEED)
    df = pd.concat([df, dups]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "Unnamed: 0", range(len(df)))
    df["reviewer_notes"] = np.where(rng.random(len(df)) < .03, "check again", "")
    return df


if __name__ == "__main__":
    clean = generate_clean()
    raw = dirty(clean)
    os.makedirs(os.path.join(ROOT, "data", "raw"), exist_ok=True)
    out = os.path.join(ROOT, "data", "raw", "legal_clauses_raw.csv")
    raw.to_csv(out, index=False)
    print(f"Clean rows generated : {len(clean)}")
    print(f"Raw rows written     : {len(raw)}  ->  {out}")
    print(clean["clause_type"].value_counts())
    print(clean["risk_level"].value_counts())
