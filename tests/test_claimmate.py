"""Unit tests for Hebrew-first ClaimMate AI localization and Scenario 1 flow."""

from __future__ import annotations

import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from source.agent import (
    AgentResponse,
    ChatMessage,
    PolicyholderProfile,
    _extract_doctor_track,
    _extract_hmo,
    _extract_plan_tier,
    _extract_prior_consultations,
    _extract_receipt_amount,
    _ConsultationEvidence,
    _fill_missing_inputs_with_llm,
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

    def test_receipt_colloquial_hebrew_from_ui(self) -> None:
        self.assertEqual(
            _extract_receipt_amount("הייתי אצל רופא מומחה פרטי וזה יצא לי 1200"),
            1200.0,
        )
        self.assertEqual(_extract_receipt_amount("הביקור יצא לי 450"), 450.0)
        self.assertIsNone(_extract_receipt_amount("אני בן 50 והייתי אצל רופא מומחה"))

    def test_hebrew_prior_consultations(self) -> None:
        self.assertEqual(_extract_prior_consultations("לא ניצלתי התייעצויות השנה"), 0)
        self.assertEqual(_extract_prior_consultations("זו הפעם הראשונה השנה"), 0)
        self.assertEqual(_extract_prior_consultations("ניצלתי 2 התייעצויות"), 2)
        self.assertEqual(_extract_prior_consultations("היו לי שתי התייעצויות"), 2)
        self.assertEqual(_extract_prior_consultations("אחת", expect_prior_reply=True), 1)
        self.assertEqual(_extract_prior_consultations("לא", expect_prior_reply=True), 0)


class Scenario1HebrewEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        # Baseline demo tests must never depend on a developer's real API key.
        self.addCleanup(patch.stopall)
        patch("source.agent._gemini_key", return_value=None).start()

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


class LLMExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = Mock()
        self.addCleanup(patch.stopall)
        patch("source.agent._gemini_key", return_value="test-key-not-real").start()
        patch("source.agent._create_gemini_client", return_value=self.client).start()

    def set_evidence(self, **values) -> None:
        fields = dict.fromkeys(_ConsultationEvidence.model_fields)
        fields.update(values)
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.parsed = _ConsultationEvidence(**fields)
        self.client.chat.completions.parse.return_value = response

    def empty_inputs(self):
        return dict.fromkeys(_ConsultationEvidence.model_fields)

    def test_extracts_missing_explicit_amount_in_hebrew(self):
        self.set_evidence(receipt_amount="זה יצא לי 1200")
        result = _fill_missing_inputs_with_llm(
            self.empty_inputs(), "זה יצא לי 1200", [],
        )
        self.assertEqual(result["receipt_amount"], 1200.0)
        self.assertIsNone(result["hmo"])
        self.client.chat.completions.parse.assert_called_once()
        self.assertEqual(self.client.chat.completions.parse.call_args.kwargs["response_format"], _ConsultationEvidence)

    def test_preserves_existing_values_and_rejects_invented_quote(self):
        self.set_evidence(hmo="כללית", receipt_amount="9999", prior_consultations_used="2")
        inputs = self.empty_inputs()
        inputs["hmo"] = "מכבי"
        result = _fill_missing_inputs_with_llm(inputs, "זה יצא לי 1200", [])
        self.assertEqual(result["hmo"], "מכבי")
        self.assertIsNone(result["receipt_amount"])
        self.assertIsNone(result["prior_consultations_used"])

    def test_uses_multi_turn_user_history_not_assistant_as_evidence(self):
        self.set_evidence(receipt_amount="זה יצא לי 1200", plan_tier="מושלם זהב")
        history = [
            ChatMessage("user", "זה יצא לי 1200"),
            ChatMessage("assistant", "האם התוכנית שלך היא מושלם זהב?"),
        ]
        result = _fill_missing_inputs_with_llm(self.empty_inputs(), "לא יודע", history)
        self.assertEqual(result["receipt_amount"], 1200.0)
        self.assertIsNone(result["plan_tier"])

    def test_no_call_when_all_inputs_known(self):
        inputs = dict(hmo="כללית", plan_tier="מושלם זהב", doctor_track="private",
                      receipt_amount=1200.0, prior_consultations_used=0)
        self.assertEqual(_fill_missing_inputs_with_llm(inputs, "שלום", []), inputs)
        self.client.chat.completions.parse.assert_not_called()

    def test_no_call_without_key(self):
        with patch("source.agent._gemini_key", return_value=None):
            inputs = self.empty_inputs()
            self.assertEqual(_fill_missing_inputs_with_llm(inputs, "שלום", []), inputs)
        self.client.chat.completions.parse.assert_not_called()

    def test_api_error_has_safe_hebrew_reply(self):
        self.client.chat.completions.parse.side_effect = RuntimeError("private-provider-error")
        reply = run_agent_turn("שאלה על רופא מומחה", [], data_dir="non_existent_dir_xyz")
        self.assertIn("מודל השפה", reply.reply)
        self.assertNotIn("private-provider-error", reply.reply)
        self.assertEqual(reply.citations, [])

    def test_live_mode_never_calculates_with_stub(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            profile = PolicyholderProfile(hmo="כללית", plan_tier="מושלם זהב", prior_consultations_used=0)
            reply = run_agent_turn('שילמתי 1200 ש"ח לרופא מומחה פרטי', [], profile, data_dir=empty_dir)
        self.assertIn("לא ניתן לחשב", reply.reply)
        self.assertNotIn("680", reply.reply)
        self.client.chat.completions.parse.assert_not_called()

    def test_live_agent_uses_extraction_to_clarify(self):
        self.set_evidence(receipt_amount="זה יצא לי 1200")
        result = run_agent_turn("הייתי אצל רופא מומחה פרטי וזה יצא לי 1200", [], data_dir="non_existent_dir_xyz")
        self.assertIn("1,200.00", result.reply)
        self.assertIn("לא יחושב החזר", result.reply)
        self.client.chat.completions.parse.assert_called_once()


class AppInterfaceTests(unittest.TestCase):
    def test_chat_input_preserves_history_and_can_reset(self) -> None:
        from streamlit.testing.v1 import AppTest

        with patch("source.agent._gemini_key", return_value=None):
            app = AppTest.from_file(str(Path(app_module.__file__))).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.chat_input), 1)
            app.chat_input[0].set_value(
                "הייתי אצל רופא מומחה פרטי וזה יצא לי 1200"
            ).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.session_state["messages"]), 2)
            self.assertIn("1,200.00", app.session_state["messages"][1].content)
            app.chat_input[0].set_value("אני בכללית").run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.session_state["messages"]), 4)
            self.assertEqual(len(app.chat_input), 1)
            next(button for button in app.button if button.label == "נקה שיחה").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.session_state["messages"], [])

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
