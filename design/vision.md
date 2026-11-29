# ClaimMate AI: Vision

**Objective:** Make Israeli health insurance (ביטוחי בריאות) rights and reimbursements accessible to policyholders across the National Health Basket (Sal HaBriut) and HMO supplemental insurance plans (Shaban), while ensuring strict mathematical accuracy and zero AI hallucinations.

**Strict Grounding Principle:** All eligibility rules, reimbursement percentages, annual caps, co-payments, and required forms must be retrieved directly from official **Kol Zchut (כל זכות)** and **Ministry of Health (משרד הבריאות)** documents stored in `data/`. The system must never rely on hardcoded policy numbers or invented figures; if a rule or document is absent from `data/`, the assistant must explicitly state what is missing and refuse to guess.

**Architecture Principle:** Strict dual-pane separation:
* **Right Pane (Deterministic Search):** Pure Python keyword search over official local Kol Zchut and Ministry of Health text documents in `data/` (no AI).
* **Left Pane (Personal AI Assistant):** Multi-step conversational agent combining RAG over `data/`, deterministic Python calculation tools (parameterized by retrieved policy values), and an Agent Loop.

| Component | System Role | Implementation File |
| :--- | :--- | :--- |
| **Knowledge Retrieval (`data/`)** | Loads, indexes, and searches official Kol Zchut and Ministry of Health documents for both keyword search and RAG context | `source/knowledge_base.py` |
| **Deterministic Calculations** | Executes pure Python math for reimbursement payouts, annual cap remaining, and co-pay calculations using figures retrieved from `data/` | `source/calculator.py` |
| **AI Agent Logic** | Conducts multi-turn clarifying dialogue in Hebrew, retrieves official clauses via RAG, invokes calculation tools, and enforces refusal when evidence is missing | `source/agent.py` |
| **User Interface** | Hebrew-first RTL Streamlit dual-pane web app with a policyholder context sidebar, deterministic search pane, and AI assistant chat pane | `source/app.py` |

## Covered Knowledge Domains
1. **Specialist Doctor Consultations (התייעצות עם רופא מומחה / חוות דעת שנייה):** Eligibility conditions, referral or specialist tier requirements, annual consultation quotas, reimbursement percentages, and per-visit caps as documented in official Kol Zchut and Ministry of Health sources in `data/`.
2. **Advanced Diagnostic Tests (בדיקות אבחנתיות מתקדמות כגון MRI / CT):** Eligibility criteria under Sal HaBriut vs. HMO supplemental plans (Shaban), referral and prior-authorization rules, waiting time/provider tracks, and co-payment or reimbursement terms as documented in `data/`.

## Target End-to-End Flow
A policyholder asks about reimbursement for a private specialist consultation (or second opinion) and provides their HMO, supplemental plan tier, and consultation receipt amount. The agent retrieves the governing clauses from `data/`, asks clarifying questions for any missing details (such as whether the doctor is on the insurer's agreement list or how many consultations were already used this year), passes the policy percentage and cap retrieved from `data/` together with the user's receipt amount into the deterministic Python calculator, and presents the exact computed reimbursement alongside source citations and claim submission steps.
