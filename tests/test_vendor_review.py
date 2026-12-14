"""Regression coverage for vendor-agreement review (run from repo root)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyser import risk_level, heading_type, review_flags, secondary_types, completeness, DraftAnalyser
from features import parse_amount, extract_features, review_durations

AMENDMENT = ("4. Unilateral Modification and No Refund. Notwithstanding anything to the contrary, "
             "Vendor may amend acceptable use and operational policies at any time by updating its portal "
             "without prior notice, and any termination by Client for any reason shall result in forfeiture "
             "of all prepaid fees plus a penalty of INR 2,50,000.")
BALANCED = ("3. Rate Card Revisions. Vendor may revise its standard pricing schedule once every twelve "
            "(12) months upon sixty (60) days' prior written notice to Client; if Client objects to a price "
            "increase, Client may terminate the affected work order and receive a pro-rata refund of prepaid unused fees.")
CAP = ("5. Indemnity and Liability Cap. Vendor shall indemnify Client against third-party claims. "
       "Except for intellectual property infringement or wilful misconduct, each Party's aggregate "
       "liability under this Agreement shall not exceed twelve (12) months of fees paid or payable.")
DATA = ("6. Personal Data and Security Safeguards. Vendor shall act as a Data Processor, "
        "follow Client's documented instructions, implement reasonable security safeguards, and notify Client "
        "within twenty-four (24) hours of becoming aware of a personal data breach.")
RESTRAINT = ("7. Exclusivity and Non-Solicitation. For eighteen (18) months following expiration or "
             "termination of this Agreement, Client shall not hire or solicit any Vendor employee who worked "
             "on the account, nor engage any competing analytics provider anywhere in India for a period of five (5) years.")

class ReviewTests(unittest.TestCase):
    def test_thresholds(self):
        for score, expected in [(0,"Low"),(39.9,"Low"),(40,"Medium"),(60.1,"Medium"),(69.9,"Medium"),(70,"High"),(100,"High")]:
            self.assertEqual(risk_level(score), expected)

    def test_amount(self):
        self.assertEqual(parse_amount(AMENDMENT), 250000)
        self.assertAlmostEqual(extract_features(AMENDMENT)["log_penalty"], 5.3979, places=4)

    def test_flags(self):
        flags = review_flags(AMENDMENT)
        self.assertIn("policy changes without notice", flags)
        self.assertIn("forfeiture of prepaid fees", flags)
        self.assertIn("termination penalty for any reason", flags)
        self.assertFalse(review_flags(BALANCED))

    def test_headings(self):
        self.assertEqual(heading_type(RESTRAINT), "Non-Compete")
        self.assertEqual(heading_type(DATA), "Other — Data Protection")
        self.assertEqual(heading_type(DATA[3:]), "Other — Data Protection")
        self.assertEqual(heading_type(BALANCED), "Other — Amendment")

    def test_durations(self):
        self.assertEqual(review_durations(RESTRAINT), [18,60])
        self.assertEqual(review_durations("twenty-four months and five years"), [24,60])
        self.assertEqual(review_durations("under the Arbitration and Conciliation Act, 1996"), [])

    def test_combined_categories(self):
        self.assertIn("Limitation of Liability", secondary_types(CAP, "Indemnification"))
        self.assertNotIn("Limitation of Liability", secondary_types("Vendor shall indemnify Client against claims.", "Indemnification"))

    def test_data_checks(self):
        checks = completeness(DATA, "Other — Data Protection")
        self.assertNotIn("breach notification procedure", checks)
        self.assertIn("sub-processor safeguards", checks)
        self.assertIn("cross-border transfer conditions", checks)
        self.assertIn("retention and deletion", checks)

    def test_saved_models_integration(self):
        engine = DraftAnalyser()
        result = engine.analyse("\n".join([BALANCED, AMENDMENT, CAP, DATA, RESTRAINT]))
        self.assertEqual(len(result["clauses"]), 5)
        by_heading = {c["clause_type"]:c for c in result["clauses"]}
        self.assertIn("Limitation of Liability", result["present_types"])
        self.assertNotIn("Limitation of Liability", result["checklist"])
        self.assertNotIn("Limitation of Liability", [m[0] for m in result["missing"]])
        self.assertEqual(result["clauses"][1]["risk_level"], "High")
        self.assertEqual(by_heading["Non-Compete"]["review_telemetry"]["maximum_duration_months"],60)
        self.assertEqual(result["overall_level"], risk_level(result["overall_score"]))

if __name__ == "__main__":
    unittest.main()
