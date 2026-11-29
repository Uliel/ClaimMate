"""Unit tests for Hebrew-first ClaimMate AI localization and Scenario 1 flow."""

from __future__ import annotations

import inspect
from pathlib import Path
import tempfile
import unittest

from source.agent import (
    AgentResponse,
    ChatMessage,
    PolicyholderProfile,
    _extract_doctor_track,
    _extract_hmo,
    _extract_plan_tier,
    _extract_prior_consultations,
    _extract_receipt_amount,
    run_agent_turn,
)
from source import app as app_module
from source.calculator import ReimbursementResult, calculate_consultation_reimbursement
from source.knowledge_base import DocumentPassage, retrieve_clauses, search_keywords


class CalculatorTests(unittest.TestCase):
    def test_eligible_capped_reimbursement(self) -> None:
        result = calculate_consultation_reimbursement(
            receipt_amount=1200.0,
            prior_consultations_used=0,
            reimbursement_rate=0.80,
            per_visit_cap=680.0,
            annual_quota=3,
        )
        self.assertEqual(
            result,
            ReimbursementResult(eligible=True, reimbursement_amount=680.0, remaining_quota=2),
        )

    def test_quota_exhausted(self) -> None:
        result = calculate_consultation_reimbursement(
            receipt_amount=1200.0,
            prior_consultations_used=3,
            reimbursement_rate=0.80,
            per_visit_cap=680.0,
            annual_quota=3,
        )
        self.assertEqual(
            result,
            ReimbursementResult(eligible=False, reimbursement_amount=0.0, remaining_quota=0),
        )


class KnowledgeBaseHebrewTests(unittest.TestCase):
    def test_hebrew_utf8_search_and_prefix_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "clalit_consultations.md"
            doc_path.write_text(
                "# כללית מושלם זהב — התייעצות עם רופא מומחה\n\n"
                "מבוטחי כללית מושלם זהב זכאים להחזר של 80% מהעלות, עד תקרה של 680 ש\"ח לביקור, "
                "עבור עד 3 התייעצויות בשנה קלנדרית במסגרת שב\"ן.\n\n"
                "# מכבי שלי — בדיקות MRI\n\n"
                "נדרשת הפניה מרופא מומחה וטופס 17.\n",
                encoding="utf-8-sig",
            )

            # Prefix matching ("בכללית" -> "כללית") and acronym ("שב״ן" -> "שב\"ן")
            results = search_keywords("בכללית שב״ן", data_dir=tmpdir)
            self.assertGreaterEqual(len(results), 1)
            self.assertIsInstance(results[0], DocumentPassage)
            self.assertEqual(results[0].source_file, "clalit_consultations.md")
            self.assertIn("680", results[0].text)

            rag_results = retrieve_clauses("כללית מושלם זהב התייעצות רופא מומחה", data_dir=tmpdir, top_k=2)
            self.assertGreaterEqual(len(rag_results), 1)
            self.assertIn("כללית מושלם זהב", rag_results[0].section_heading)

    def test_missing_data_dir_returns_empty(self) -> None:
        self.assertEqual(search_keywords("כללית", data_dir="non_existent_dir_xyz"), [])
        self.assertEqual(retrieve_clauses("רופא מומחה", data_dir="non_existent_dir_xyz"), [])


class AgentHebrewExtractionTests(unittest.TestCase):
    def test_hebrew_hmo_extraction_with_prefixes(self) -> None:
        self.assertEqual(_extract_hmo("אני מבוטח בכללית"), "כללית")
        self.assertEqual(_extract_hmo("יש לי מכבי שלי"), "מכבי")
        self.assertEqual(_extract_hmo("למאוחדת שיא"), "מאוחדת")
        self.assertEqual(_extract_hmo("מלאומית זהב"), "לאומית")

    def test_no_false_positive_on_sheli_kesef_adif(self) -> None:
        self.assertIsNone(_extract_plan_tier("כמה כסף אקבל מהביטוח המשלים שלי?"))
        self.assertIsNone(_extract_plan_tier("האם עדיף ללכת לרופא פרטי?"))
        self.assertEqual(_extract_plan_tier("שלי", expect_tier_reply=True), "שלי")
        self.assertEqual(_extract_plan_tier("מכבי שלי"), "מכבי שלי")

    def test_hebrew_doctor_track(self) -> None:
        self.assertEqual(_extract_doctor_track("הייתי אצל אורתופד פרטי"), "private")
        self.assertEqual(_extract_doctor_track("הרופא לא בהסדר של הקופה"), "private")
        self.assertEqual(_extract_doctor_track("זה היה רופא בהסדר"), "arrangement")

    def test_hebrew_receipt_amounts(self) -> None:
        self.assertEqual(_extract_receipt_amount('שילמתי 1,200 ש"ח'), 1200.0)
        self.assertEqual(_extract_receipt_amount("העלות הייתה 850 ש״ח"), 850.0)
        self.assertEqual(_extract_receipt_amount("שילמתי 900 שקלים"), 900.0)
        self.assertEqual(_extract_receipt_amount("1200", expect_amount_reply=True), 1200.0)

    def test_hebrew_prior_consultations(self) -> None:
        self.assertEqual(_extract_prior_consultations("לא ניצלתי התייעצויות השנה"), 0)
        self.assertEqual(_extract_prior_consultations("זו הפעם הראשונה השנה"), 0)
        self.assertEqual(_extract_prior_consultations("ניצלתי 2 התייעצויות"), 2)
        self.assertEqual(_extract_prior_consultations("היו לי שתי התייעצויות"), 2)
        self.assertEqual(_extract_prior_consultations("אחת", expect_prior_reply=True), 1)
        self.assertEqual(_extract_prior_consultations("לא", expect_prior_reply=True), 0)


class Scenario1HebrewEndToEndTests(unittest.TestCase):
    def test_multiturn_hebrew_scenario_1_with_hebrew_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "clalit_shaban.md"
            doc_path.write_text(
                "# כללית מושלם זהב — ייעוץ מומחה פרטי\n\n"
                "החזר של 75% מעלות הייעוץ, עד תקרה של 620 ש\"ח לביקור, "
                "עד 3 התייעצויות בשנה קלנדרית.\n",
                encoding="utf-8",
            )

            turn1_msg = 'הייתי אתמול אצל אורתופד מומחה פרטי ושילמתי 1,200 ש"ח. כמה החזר אקבל מהביטוח המשלים של קופת החולים?'
            resp1 = run_agent_turn(turn1_msg, history=[], profile=None, data_dir=tmpdir)
            self.assertIsInstance(resp1, AgentResponse)
            self.assertIn("קופת חולים", resp1.reply)
            self.assertIn("1,200.00 ש\"ח", resp1.reply)
            self.assertIn("פרטי (מסלול החזר)", resp1.reply)
            self.assertIn("כמה", resp1.reply)

            history = [
                ChatMessage(role="user", content=turn1_msg),
                ChatMessage(role="assistant", content=resp1.reply),
            ]
            turn2_msg = "אני בכללית מושלם זהב, ולא ניצלתי התייעצויות השנה."
            resp2 = run_agent_turn(turn2_msg, history=history, profile=None, data_dir=tmpdir)

            # 75% of 1200 = 900, capped at 620; remaining quota = 3 - 0 - 1 = 2
            self.assertIn("הערכת החזר עבור התייעצות עם רופא מומחה", resp2.reply)
            self.assertIn("כללית — מושלם זהב", resp2.reply)
            self.assertIn("620.00 ש\"ח", resp2.reply)
            self.assertIn("**2**", resp2.reply)
            self.assertIn("הנתונים נשלפו ממסמכים רשמיים", resp2.reply)
            self.assertEqual(resp2.citations, ["clalit_shaban.md"])

    def test_hebrew_scenario_1_with_stub_and_sidebar_profile(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            profile = PolicyholderProfile(
                hmo="מכבי",
                plan_tier="מכבי שלי",
                prior_consultations_used=1,
            )
            msg = 'שילמתי 1,200 ש"ח לאורתופד פרטי, כמה החזר מגיע לי?'
            resp = run_agent_turn(msg, history=[], profile=profile, data_dir=empty_dir)

            self.assertIn("STUB", resp.reply)
            self.assertIn("מכבי — מכבי שלי", resp.reply)
            self.assertIn("680.00 ש\"ח", resp.reply)
            self.assertIn("**1**", resp.reply)
            self.assertEqual(resp.citations, [])

    def test_hebrew_arrangement_track_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            resp = run_agent_turn("הייתי אצל מומחה בהסדר של כללית מושלם זהב", history=[], data_dir=empty_dir)
            self.assertIn("הסדר", resp.reply)
            self.assertIn("השתתפות עצמית", resp.reply)

    def test_hebrew_out_of_scope_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            resp = run_agent_turn(
                "עברתי תאונת עבודה וקיבלתי פינוי באמבולנס, כמה ישלם ביטוח לאומי?",
                history=[],
                data_dir=empty_dir,
            )
            self.assertIn("איני יכול לענות", resp.reply)
            self.assertEqual(resp.citations, [])


class AppInterfaceTests(unittest.TestCase):
    def test_app_signatures_and_hebrew_rtl_constants(self) -> None:
        self.assertEqual(app_module._HMO_OPTIONS, ["לא צוין", "כללית", "מכבי", "מאוחדת", "לאומית"])
        self.assertIn("מושלם זהב", app_module._TIER_OPTIONS)
        self.assertIn("מכבי שלי", app_module._TIER_OPTIONS)
        self.assertIn("direction: rtl;", app_module._RTL_CSS)
        self.assertIn("text-align: right;", app_module._RTL_CSS)

        self.assertEqual(list(inspect.signature(app_module.render_sidebar).parameters), [])
        self.assertEqual(list(inspect.signature(app_module.render_assistant_pane).parameters), ["profile"])
        self.assertEqual(list(inspect.signature(app_module.render_search_pane).parameters), [])
        self.assertEqual(list(inspect.signature(app_module.main).parameters), [])


if __name__ == "__main__":
    unittest.main()
