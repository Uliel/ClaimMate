# ClaimMate AI: Module Architecture Design

This document defines how the ClaimMate AI MVP is divided into single-responsibility Python modules under `source/`, backed by official **Kol Zchut** and **Ministry of Health** documents stored in `data/`.

> **Design Rules:**
> * Each module owns exactly one layer of responsibility.
> * All policy rules, percentages, caps, quotas, and co-payments must originate from `data/` at runtime—no module may hardcode policy numbers.
> * Modules marked **`[Used in Scenario 1]`** participate in the Scenario 1 specialist consultation reimbursement flow defined in `design/scenarios.md`.

---

## 1. Module Division & Single Responsibilities

| Module | Area of Responsibility | Scenario 1 | Depends On |
| :--- | :--- | :--- | :--- |
| **`source/knowledge_base.py`** | Official knowledge retrieval from `data/` (deterministic keyword search + RAG clause retrieval) | **`[Used in Scenario 1]`** | `data/` |
| **`source/calculator.py`** | Deterministic Python arithmetic for reimbursements, caps, quotas, and co-pays | **`[Used in Scenario 1]`** | None (pure math) |
| **`source/agent.py`** | AI agent loop, RAG orchestration, clarifying dialogue, tool calling, and refusal logic | **`[Used in Scenario 1]`** | `source/knowledge_base.py`, `source/calculator.py` |
| **`source/app.py`** | Streamlit dual-pane UI, sidebar profile state, and request routing | **`[Used in Scenario 1]`** | `source/knowledge_base.py`, `source/agent.py` |

### `source/knowledge_base.py` — Official Knowledge Retrieval (`data/`) `[Used in Scenario 1]`
* **Sole Responsibility:** Loading, indexing, and retrieving official **Kol Zchut** and **Ministry of Health** documents from `data/`.
* **What it provides:**
  * **Deterministic Keyword Search (for Right Pane):** Pure Python keyword/phrase matching that returns matching filenames, section headings, and verbatim excerpts without any AI involvement.
  * **Clause Retrieval / RAG (for Agent):** Ranked passage retrieval that returns relevant official clauses, source filenames, and metadata for specialist consultations and advanced diagnostic tests (MRI/CT).
* **Strict Boundaries:** Never calls an LLM, never performs financial calculations, and contains zero hardcoded policy thresholds.

### `source/calculator.py` — Deterministic Calculations `[Used in Scenario 1]`
* **Sole Responsibility:** Executing exact, repeatable Python calculations for health insurance reimbursements, annual consultation quotas, and diagnostic test co-payments.
* **What it provides:**
  * **Specialist Consultation Reimbursement Calculation:** Accepts user inputs (receipt amount, consultations already used this calendar year) alongside **policy parameters retrieved from `data/`** (reimbursement percentage, per-visit cap, annual consultation limit), verifies quota eligibility, and computes the exact payout and remaining quota.
  * **Advanced Diagnostic Test Co-Pay / Reimbursement Calculation:** Accepts test cost (if private/Shaban) and **policy parameters retrieved from `data/`** (fixed co-pay, percentage, or cap) to compute exact out-of-pocket cost or refund.
* **Strict Boundaries:** Stores **no** hardcoded percentages, caps, or HMO rules. It does not read `data/` directly and does not call an LLM; every policy parameter must be supplied explicitly by the caller.

### `source/agent.py` — AI Agent Logic `[Used in Scenario 1]`
* **Sole Responsibility:** Running the multi-turn conversational agent loop in Hebrew, grounding every claim in retrieved `data/` passages, asking clarifying questions, invoking deterministic calculation tools, and refusing to guess when evidence is absent.
* **What it provides:**
  * Parses Hebrew (and English) policyholder inputs alongside any profile fields passed from the UI (HMO names such as `כללית`, `מכבי`, `מאוחדת`, `לאומית`, Shaban tiers, `פרטי` vs. `הסדר`, ILS amounts, and prior visits).
  * Requests relevant official clauses from `source/knowledge_base.py`.
  * Identifies missing user details required by the retrieved rules and responds in natural Hebrew with concise clarifying questions.
  * Extracts the exact policy figures (percentages, caps, quotas, co-pays) exclusively from the retrieved `data/` excerpts and delegates arithmetic to `source/calculator.py` via tool calling.
  * Enforces strict scope and evidence boundaries: if the query is outside the two supported domains or `data/` lacks the required rule/figure, skips `source/calculator.py` and clearly informs the user in Hebrew what is missing.
* **Strict Boundaries:** Never performs math in LLM text, never reads `data/` files directly (always goes through `source/knowledge_base.py`), and has no Streamlit UI dependencies.

### `source/app.py` — User Interface `[Used in Scenario 1]`
* **Sole Responsibility:** Presenting the Hebrew-first, full-RTL dual-pane Streamlit web interface, managing session state, and routing user actions to the backend modules.
* **What it provides:**
  * **Sidebar (Policyholder Profile):** Captures optional user context (HMO, supplemental tier, prior consultations used) stored in UI session state.
  * **Left Pane (Personal AI Assistant):** Displays the multi-turn conversation and sends user messages + profile context to `source/agent.py`.
  * **Right Pane (Deterministic Search):** Accepts keyword queries and sends them directly to `source/knowledge_base.py` to display verbatim clauses and source filenames with zero AI processing.
* **Strict Boundaries:** Contains no policy logic, no calculation formulas, and no LLM prompt/orchestration logic.

---

## 2. Module Usage Across Scenarios & Panes

| Flow | `source/app.py` | `source/agent.py` | `source/knowledge_base.py` | `source/calculator.py` |
| :--- | :---: | :---: | :---: | :---: |
| **Scenario 1: Specialist Consultation Reimbursement** | Yes | Yes | Yes | Yes |
| **Scenario 2: Advanced Diagnostic Test (MRI/CT)** | Yes | Yes | Yes | Yes (when numeric co-pay/refund applies) |
| **Scenario 3: Out-of-Scope / Missing Document** | Yes | Yes | Yes (returns no match) | **No** (refuses to guess) |
| **Right Pane: Direct Keyword Search** | Yes | **No** | Yes | **No** |

---

## 3. Step-by-Step Information Flow (Scenario 1)

The diagram below illustrates the dual-pane separation and the modules involved in Scenario 1 (Specialist Doctor Consultation Reimbursement Calculation):

```mermaid
flowchart LR
    User["Policyholder"] -->|"1. Chat input + Profile"| UI["source/app.py (UI)"]
    User -.->|"Right Pane Keyword Query"| UI
    UI -.->|"Direct Search (No AI)"| KB["source/knowledge_base.py"]
    UI -->|"2. Message + History + Profile"| Agent["source/agent.py (AI Agent)"]
    Agent -->|"3. Query specialist rules"| KB
    KB -->|"4. Read official docs"| Data[("data/ (Kol Zchut & MoH)")]
    Data -->|"5. Raw document text"| KB
    KB -->|"6. Grounded clauses + citations"| Agent
    Agent -->|"7. Clarifying questions (if needed)"| UI
    UI -->|"8. User answers (HMO, tier, prior visits)"| Agent
    Agent -->|"9. Receipt + retrieved rate, cap, quota"| Calc["source/calculator.py (Calculator)"]
    Calc -->|"10. Exact payout + remaining quota"| Agent
    Agent -->|"11. Grounded answer + citations"| UI
    UI -->|"12. Rendered response"| User
```

### Detailed Step-by-Step Walkthrough (Scenario 1)

1. **User Input Capture (`source/app.py`):**
   The policyholder enters a specialist consultation question in Hebrew in the Assistant chat pane (e.g., *"הייתי אתמול אצל אורתופד מומחה פרטי ושילמתי 1,200 ש\"ח. כמה החזר אקבל מהביטוח המשלים של קופת החולים?"*), alongside any profile attributes already filled in the RTL sidebar (HMO, Shaban tier, prior consultations used).
2. **UI-to-Agent Handoff (`source/app.py` → `source/agent.py`):**
   `source/app.py` appends the message to session chat history and passes the conversation history plus sidebar profile context to `source/agent.py`.
3. **Official Clause Retrieval (`source/agent.py` → `source/knowledge_base.py` → `data/`):**
   `source/agent.py` asks `source/knowledge_base.py` for official Kol Zchut and Ministry of Health clauses covering specialist doctor consultations / second opinions. `source/knowledge_base.py` reads from `data/` and returns the matching text passages along with source file citations.
4. **Gap Check & Clarifying Dialogue (`source/agent.py` → `source/app.py` → User):**
   Comparing the retrieved rules from `data/` against the user's message and sidebar context, `source/agent.py` identifies any missing required inputs (such as the user's HMO/Shaban tier, whether the specialist is an arrangement vs. private reimbursement doctor, or how many consultations were already used this calendar year). `source/agent.py` returns a clarifying question to `source/app.py`, which renders it to the user.
5. **Follow-Up Turn (`User` → `source/app.py` → `source/agent.py`):**
   The policyholder replies with the missing details. `source/app.py` forwards the updated conversation to `source/agent.py`, which confirms it now has both the user's inputs and the exact policy rules (percentage, per-visit cap, and annual quota) retrieved from `data/` via `source/knowledge_base.py`.
   *(If any required policy figure is absent from `data/`, `source/agent.py` stops here and reports what is missing rather than guessing.)*
6. **Deterministic Calculation (`source/agent.py` → `source/calculator.py`):**
   `source/agent.py` invokes the specialist reimbursement calculation tool in `source/calculator.py`, passing two distinct sets of arguments:
   * **User inputs:** receipt amount (1,200 ILS) and prior consultations used this year.
   * **Retrieved policy parameters from `data/`:** exact reimbursement percentage, per-visit cap, and annual consultation quota.
   `source/calculator.py` performs deterministic Python arithmetic and returns a structured result containing quota eligibility, the exact reimbursement amount, and remaining annual consultations.
7. **Grounded Response & Rendering (`source/agent.py` → `source/app.py` → User):**
   `source/agent.py` formats a clear explanation combining the exact numbers returned by `source/calculator.py`, the required claim submission documents specified in the `data/` passages, and explicit citations to the source files in `data/`. `source/app.py` renders this response in the Left Pane chat.
8. **Optional Verification in Right Pane (`User` → `source/app.py` → `source/knowledge_base.py`):**
   At any point, the policyholder can type keywords (such as the HMO or consultation term) into the Right Pane search box. `source/app.py` routes that query directly to `source/knowledge_base.py`'s deterministic keyword search—completely bypassing `source/agent.py` and `source/calculator.py`—to display the raw official clauses from `data/`.
