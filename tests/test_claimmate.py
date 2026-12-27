"""Unit tests for Hebrew-first ClaimMate AI localization and Scenario 1 flow."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace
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
    _run_reimbursement_tool_call,
    _REIMBURSEMENT_TOOL_NAME,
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
        self.client.chat.completions.create.return_value = _route_response()
        self.client.chat.completions.parse.side_effect = RuntimeError("private-provider-error")
        reply = run_agent_turn("שאלה על רופא מומחה", [], data_dir="non_existent_dir_xyz")
        self.assertIn("מודל השפה", reply.reply)
        self.assertNotIn("private-provider-error", reply.reply)
        self.assertEqual(reply.citations, [])

    def test_live_mode_never_calculates_with_stub(self):
        self.client.chat.completions.create.side_effect = [
            _route_response(), _tool_response(), _final_response("החזר מומצא 9999"),
        ]
        with tempfile.TemporaryDirectory() as empty_dir:
            profile = PolicyholderProfile(hmo="כללית", plan_tier="מושלם זהב", prior_consultations_used=0)
            reply = run_agent_turn('שילמתי 1200 ש"ח לרופא מומחה פרטי', [], profile, data_dir=empty_dir)
        self.assertIn("לא ניתן לחשב", reply.reply)
        self.assertNotIn("680", reply.reply)
        self.client.chat.completions.parse.assert_not_called()

    def test_live_agent_uses_extraction_to_clarify(self):
        self.client.chat.completions.create.return_value = _route_response()
        self.set_evidence(receipt_amount="זה יצא לי 1200")
        result = run_agent_turn("הייתי אצל רופא מומחה פרטי וזה יצא לי 1200", [], data_dir="non_existent_dir_xyz")
        self.assertIn("1,200.00", result.reply)
        self.assertIn("לא יחושב החזר", result.reply)
        self.client.chat.completions.parse.assert_called_once()


def _tool_response(arguments='{"receipt_amount":1200,"prior_consultations_used":0}',
                   name=_REIMBURSEMENT_TOOL_NAME, call_id="call_test"):
    call = SimpleNamespace(
        type="function", id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=None, tool_calls=[call])
    )])


def _route_response(name="route_consultation", excerpt="רופא מומחה"):
    return _tool_response(name=name, arguments=json.dumps({"request_excerpt": excerpt}))


def _final_response(text):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=text, tool_calls=None)
    )])


class ToolCallingTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.addCleanup(patch.stopall)
        patch("source.agent._gemini_key", return_value="test-key").start()
        patch("source.agent._create_gemini_client", return_value=self.client).start()
        self.inputs = dict(hmo="כללית", plan_tier="מושלם זהב", doctor_track="private",
                           receipt_amount=1200.0, prior_consultations_used=0)
        # Synthetic test fixture, never actual policy advice.
        self.passage = DocumentPassage(
            source_file="synthetic_test.md",
            section_heading="כללית מושלם זהב — ייעוץ מומחה פרטי",
            text='החזר של 75% מעלות הייעוץ, עד תקרה של 620 ש"ח לביקור, עד 3 התייעצויות בשנה קלנדרית.',
        )

    def run_with(self, first=None, passages=None, answer="החזר מומצא 9999"):
        self.client.chat.completions.create.side_effect = [
            first if first is not None else _tool_response(), _final_response(answer),
        ]
        return _run_reimbursement_tool_call(
            self.inputs, [self.passage] if passages is None else passages,
        )

    def payload(self):
        second = self.client.chat.completions.create.call_args_list[1].kwargs
        return json.loads(second["messages"][-1]["content"])

    def test_four_steps_tool_round_trip_and_safe_reply(self):
        with patch("source.agent.calculate_consultation_reimbursement",
                   wraps=calculate_consultation_reimbursement) as calculator:
            reply = self.run_with()
        calculator.assert_called_once_with(
            receipt_amount=1200.0, prior_consultations_used=0,
            reimbursement_rate=0.75, per_visit_cap=620.0, annual_quota=3,
        )
        calls = self.client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 2)
        tool = calls[0].kwargs["tools"][0]["function"]
        self.assertEqual(tool["name"], _REIMBURSEMENT_TOOL_NAME)
        self.assertNotIn("reimbursement_rate", tool["parameters"]["properties"])
        second = calls[1].kwargs["messages"]
        self.assertEqual(second[-2].tool_calls[0].id, second[-1]["tool_call_id"])
        self.assertEqual(second[-1]["role"], "tool")
        self.assertEqual(self.payload()["status"], "calculated")
        self.assertEqual(self.payload()["reimbursement_amount"], 620.0)
        self.assertEqual(self.payload()["remaining_quota"], 2)
        self.assertIn("620.00", reply.reply)
        self.assertNotIn("9999", reply.reply)
        self.assertEqual(reply.citations, ["synthetic_test.md"])

    def test_missing_policy_returns_tool_result_without_calculation(self):
        with patch("source.agent.calculate_consultation_reimbursement") as calculator:
            reply = self.run_with(passages=[])
        calculator.assert_not_called()
        self.assertEqual(self.payload()["status"], "missing_policy")
        self.assertIn("לא ניתן לחשב", reply.reply)
        self.assertEqual(reply.citations, [])

    def test_wrong_plan_does_not_calculate(self):
        wrong = DocumentPassage("other.md", "מכבי שלי", self.passage.text)
        with patch("source.agent.calculate_consultation_reimbursement") as calculator:
            reply = self.run_with(passages=[wrong])
        calculator.assert_not_called()
        self.assertEqual(self.payload()["status"], "missing_policy")

    def test_invalid_arguments_are_returned_as_tool_error(self):
        for args in (
            '{"receipt_amount":9999,"prior_consultations_used":0}',
            '{"receipt_amount":1200,"prior_consultations_used":0,"reimbursement_rate":1}',
            '{"receipt_amount":1200,"prior_consultations_used":true}',
            'not-json',
        ):
            with self.subTest(args=args):
                self.client.reset_mock()
                with patch("source.agent.calculate_consultation_reimbursement") as calculator:
                    reply = self.run_with(first=_tool_response(arguments=args))
                calculator.assert_not_called()
                self.assertEqual(self.payload()["status"], "invalid_arguments")
                self.assertIn("שגיאה", reply.reply)

    def test_unknown_tool_is_not_executed(self):
        with patch("source.agent.calculate_consultation_reimbursement") as calculator:
            reply = self.run_with(first=_tool_response(name="invented_tool"))
        calculator.assert_not_called()
        self.assertEqual(self.client.chat.completions.create.call_count, 1)
        self.assertIn("שגיאה", reply.reply)

    def test_missing_tool_call_is_not_treated_as_answer(self):
        with patch("source.agent.calculate_consultation_reimbursement") as calculator:
            reply = self.run_with(first=_final_response("החזר מומצא 9999"))
        calculator.assert_not_called()
        self.assertNotIn("9999", reply.reply)

    def test_provider_error_does_not_leak(self):
        self.client.chat.completions.create.side_effect = RuntimeError("secret-error")
        reply = _run_reimbursement_tool_call(self.inputs, [self.passage])
        self.assertIn("שגיאה", reply.reply)
        self.assertNotIn("secret-error", reply.reply)

    def test_app_agent_path_uses_real_tool_protocol_with_mock_provider(self):
        profile = PolicyholderProfile("כללית", "מושלם זהב", 0)
        self.client.chat.completions.create.side_effect = [_route_response(), _tool_response(), _final_response("9999")]
        with patch("source.agent.retrieve_clauses", return_value=[self.passage]):
            reply = run_agent_turn('שילמתי 1200 ש"ח לרופא מומחה פרטי', [], profile)
        self.assertEqual(self.client.chat.completions.create.call_count, 3)
        self.assertIn("620.00", reply.reply)
        self.client.chat.completions.parse.assert_not_called()


class RequestRoutingTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.addCleanup(patch.stopall)
        patch("source.agent._gemini_key", return_value="test-key").start()
        patch("source.agent._create_gemini_client", return_value=self.client).start()
        self.calc = patch("source.agent.calculate_consultation_reimbursement").start()

    def ask(self, text, response, history=None):
        self.client.chat.completions.create.return_value = response
        return run_agent_turn(text, history or [], data_dir="non_existent_dir_xyz")

    def test_diagnostic_route_selects_tool_without_consultation_calculation(self):
        reply = self.ask("הרופא הפנה אותי ל MRI, האם יש החזר?",
                         _route_response("route_diagnostic_test", "MRI"))
        self.assertIn("בדיקה אבחנתית", reply.reply)
        self.assertIn("ללא מקור מתאים", reply.reply)
        self.calc.assert_not_called()
        self.client.chat.completions.parse.assert_not_called()
        call = self.client.chat.completions.create.call_args.kwargs
        self.assertEqual(len(call["tools"]), 4)
        self.assertEqual(self.client.chat.completions.create.call_count, 1)

    def test_diagnostic_followup_does_not_enter_consultation(self):
        history = [ChatMessage("user", "אני צריכה CT")]
        reply = self.ask("העלות היא 1200", _route_response(
            "route_diagnostic_test", "CT"), history)
        self.assertIn("בדיקה אבחנתית", reply.reply)
        self.calc.assert_not_called()

    def test_wrong_route_cannot_calculate_for_diagnostic(self):
        reply = self.ask("שילמתי לרופא מומחה על MRI",
                         _route_response("route_consultation", "רופא מומחה"))
        self.assertIn("האם תרצו", reply.reply)
        self.calc.assert_not_called()

    def test_outside_route_refuses(self):
        reply = self.ask("כמה משלמים על טיפול שורש?",
                         _route_response("route_out_of_scope", "טיפול שורש"))
        self.assertIn("מחוץ לתחום", reply.reply)
        self.calc.assert_not_called()

    def test_ambiguous_route_requests_clarification(self):
        reply = self.ask("שלום", _route_response("route_clarification", "שלום"))
        self.assertIn("האם תרצו", reply.reply)
        self.calc.assert_not_called()

    def test_invalid_route_rejected(self):
        multiple = _route_response()
        multiple.choices[0].message.tool_calls *= 2
        for response in (_route_response("invented", "רופא מומחה"),
                         _route_response(excerpt="invented quote"),
                         _final_response("9999"), multiple):
            with self.subTest(response=response):
                reply = self.ask("רופא מומחה", response)
                self.assertIn("לא ניתן היה לסווג", reply.reply)
                self.calc.assert_not_called()

    def test_no_key_diagnostic_never_uses_api_or_calculator(self):
        with patch("source.agent._gemini_key", return_value=None):
            reply = run_agent_turn("יש לי הפניה ל CT", [])
        self.assertIn("בדיקה אבחנתית", reply.reply)
        self.client.chat.completions.create.assert_not_called()
        self.calc.assert_not_called()

    def test_topic_switch_discards_previous_diagnostic_amount(self):
        self.client.chat.completions.create.return_value = _route_response()
        with patch("source.agent._fill_missing_inputs_with_llm",
                   side_effect=lambda inputs, *_: inputs) as fill:
            reply = run_agent_turn("אני רוצה לבדוק החזר על רופא מומחה פרטי", [
                ChatMessage("user", "שילמתי 1200 על MRI"),
                ChatMessage("assistant", "פרטי הבדיקה"),
            ])
        self.assertIsNone(fill.call_args.args[0]["receipt_amount"])
        self.assertIn("סכום", reply.reply)
        self.calc.assert_not_called()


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
