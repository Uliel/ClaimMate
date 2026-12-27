"""Dual-pane Streamlit web interface for ClaimMate AI (Hebrew-first RTL)."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st

from source.agent import AgentResponse, ChatMessage, PolicyholderProfile, run_agent_turn
from source.knowledge_base import DocumentPassage, search_keywords

_HMO_OPTIONS = ["לא צוין", "כללית", "מכבי", "מאוחדת", "לאומית"]
_TIER_OPTIONS = [
    "לא צוין",
    "מושלם זהב",
    "מושלם פלטינום",
    "מכבי כסף",
    "מכבי זהב",
    "מכבי שלי",
    "מאוחדת עדיף",
    "מאוחדת שיא",
    "לאומית כסף",
    "לאומית זהב",
    "אחר",
]

_RTL_CSS = """
<style>
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
[data-testid="stHorizontalBlock"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stSidebar"],
[data-testid="stSidebarContent"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stChatMessage"],
[data-testid="stChatMessageContent"],
[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"],
[data-testid="stAlert"],
[data-testid="stWidgetLabel"] {
    direction: rtl;
    text-align: right;
}
.stTextInput input,
.stTextArea textarea,
.stChatInput textarea,
.stNumberInput input,
[data-baseweb="select"],
[data-baseweb="select"] * ,
[data-baseweb="popover"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stCheckbox"] label,
[data-testid="stButton"] button,
[data-testid="stFormSubmitButton"] button,
[data-testid="stExpander"] summary,
[data-testid="stExpanderDetails"] {
    direction: rtl;
    text-align: right;
}
code, pre {
    direction: ltr;
    unicode-bidi: isolate;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 3.25rem;
    padding-bottom: 1rem;
}
.st-key-claim_chat_history > [data-testid="stVerticalBlock"],
.st-key-claim_chat_history {
    scroll-behavior: auto;
}
[data-testid="stChatMessage"] {
    border-radius: 0.85rem;
}
[data-testid="stChatInput"] textarea {
    direction: rtl;
    text-align: right;
}
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] {
        padding-inline: 1rem;
    }
}
</style>
"""


def render_sidebar() -> PolicyholderProfile:
    """Render sidebar inputs for optional policyholder profile context.

    Returns:
        The current ``PolicyholderProfile`` stored in UI session state.
    """
    with st.sidebar:
        st.header("פרופיל מבוטח")
        st.caption("פרטים אופציונליים המועברים לעוזר האישי. ניתן להשאיר ריק ולהשלים בשיחה.")

        selected_hmo = st.selectbox("קופת חולים", _HMO_OPTIONS, key="profile_hmo")
        selected_tier = st.selectbox("תוכנית ביטוח משלים (שב\"ן)", _TIER_OPTIONS, key="profile_tier")
        custom_tier = ""
        if selected_tier == "אחר":
            custom_tier = st.text_input("ציינו את שם התוכנית", key="profile_custom_tier")

        know_prior = st.checkbox("ציון מספר התייעצויות קודמות שנוצלו השנה", key="profile_know_prior")
        prior_used: int | None = None
        if know_prior:
            prior_used = int(
                st.number_input(
                    "התייעצויות קודמות שנתבעו בשנה הקלנדרית הנוכחית",
                    min_value=0,
                    max_value=50,
                    value=0,
                    step=1,
                    key="profile_prior_count",
                )
            )

        st.divider()
        if st.button("נקה שיחה", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["citations_by_index"] = {}
            st.rerun()

    hmo = None if selected_hmo == "לא צוין" else selected_hmo
    if selected_tier == "לא צוין":
        plan_tier = None
    elif selected_tier == "אחר":
        plan_tier = custom_tier.strip() or None
    else:
        plan_tier = selected_tier

    profile = PolicyholderProfile(
        hmo=hmo,
        plan_tier=plan_tier,
        prior_consultations_used=prior_used,
    )
    st.session_state["profile"] = profile
    return profile


def render_assistant_pane(profile: PolicyholderProfile) -> None:
    """Render the Left Pane conversational AI assistant and route turns to ``source.agent``."""
    st.subheader("עוזר אישי חכם")
    st.caption("שאלו על זכויות, החזרים או בדיקות אבחנתיות.")

    messages: list[ChatMessage] = st.session_state.setdefault("messages", [])
    citations_by_index: dict[int, list[str]] = st.session_state.setdefault("citations_by_index", {})

    # Only the message history scrolls; the composer is outside it.
    with st.container(height=400, border=True, key="claim_chat_history", autoscroll=True):
        if not messages:
            with st.chat_message("assistant"):
                st.markdown("שלום! איך אוכל לעזור לכם להבין את זכויות הביטוח שלכם?")
                st.caption('לדוגמה: שילמתי 1,200 ש"ח לרופא מומחה פרטי. איך בודקים החזר?')
        for idx, message in enumerate(messages):
            with st.chat_message(message.role):
                st.markdown(message.content)
                citations = citations_by_index.get(idx, [])
                if message.role == "assistant" and citations:
                    st.caption("מקורות: " + ", ".join(f"`{src}`" for src in citations))

    user_input = st.chat_input("כתבו שאלה או השלימו פרטים...", key="claim_chat_input")
    st.caption("הדגמת לימודים: אין להזין מידע אישי או רפואי אמיתי.")

    if user_input and user_input.strip():
        clean_input = user_input.strip()
        prior_history = list(messages)
        with st.spinner("בודק את השאלה..."):
            response: AgentResponse = run_agent_turn(
                user_message=clean_input,
                history=prior_history,
                profile=profile,
            )
        messages.append(ChatMessage(role="user", content=clean_input))
        assistant_index = len(messages)
        messages.append(ChatMessage(role="assistant", content=response.reply))
        if response.citations:
            citations_by_index[assistant_index] = response.citations
        st.rerun()


def render_search_pane() -> None:
    """Render the Right Pane deterministic keyword search routed directly to ``source.knowledge_base``."""
    st.subheader("חיפוש במקורות רשמיים")
    st.caption("חיפוש ישיר במסמכים המקומיים, ללא AI.")

    with st.form("keyword_search_form"):
        query = st.text_input(
            "מילות מפתח לחיפוש",
            value=st.session_state.get("search_query", ""),
            placeholder="לדוגמה: רופא מומחה, כללית, טופס 17",
        )
        st.form_submit_button("חיפוש סעיפים", use_container_width=True)

    st.session_state["search_query"] = query

    if not query.strip():
        st.caption("כאן יופיעו הסעיפים התואמים לחיפוש.")
        return

    passages: list[DocumentPassage] = search_keywords(query.strip())
    if not passages:
        st.warning(
            "לא נמצאו קטעים תואמים. ייתכן שאין מסמכים בתיקיית `data/` התואמים למילות החיפוש, "
            "או שהתיקייה עדיין אינה מכילה קבצים."
        )
        return

    st.caption(f"מוצגים {len(passages)} קטעים תואמים:")
    with st.container(height=290, border=True, key="claim_search_results"):
        for idx, passage in enumerate(passages, start=1):
            heading = passage.section_heading or "קטע מתוך מסמך"
            with st.expander(f"{passage.source_file} — {heading}", expanded=(idx == 1)):
                st.markdown(passage.text)


def main() -> None:
    """Initialize Streamlit state and render the sidebar and dual-pane RTL layout."""
    st.set_page_config(page_title="ClaimMate AI — עוזר זכויות בריאות", page_icon="🩺", layout="wide", initial_sidebar_state="auto")
    st.markdown(_RTL_CSS, unsafe_allow_html=True)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("citations_by_index", {})
    st.session_state.setdefault("search_query", "")

    profile = render_sidebar()

    st.title("ClaimMate AI")
    st.caption("בדיקת זכויות ביטוח בריאות בישראל")

    left_pane, right_pane = st.columns([3, 2], gap="medium")
    with left_pane:
        render_assistant_pane(profile)
    with right_pane:
        render_search_pane()


if __name__ == "__main__":
    main()
