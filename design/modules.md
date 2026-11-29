# ClaimMate AI: Module Architecture Design

This document defines how the ClaimMate AI MVP is divided into single-responsibility Python modules under `src/`, backed by official **Kol Zchut** and **Ministry of Health** documents stored in `data/`.

> **Design Rules:**
> * Each module owns exactly one layer of responsibility.
> * All policy rules, percentages, caps, quotas, and co-payments must originate from `data/` at runtime—no module may hardcode policy numbers.
> * Modules marked **`[Used in Scenario 1]`** participate in the Scenario 1 specialist consultation reimbursement flow defined in `design/scenarios.md`.

---

## 1. Module Division & Single Responsibilities

| Module | Area of Responsibility | Scenario 1 | Depends On |
| :--- | :--- | :--- | :--- |
| **`src/knowledge_base.py`** | Official knowledge retrieval from `data/` (deterministic keyword search + RAG clause retrieval) | **`[Used in Scenario 1]`** | `data/` |
| **`src/calculator.py`** | Deterministic Python arithmetic for reimbursements, caps, quotas, and co-pays | **`[Used in Scenario 1]`** | None (pure math) |
| **`src/agent.py`** | AI agent loop, RAG orchestration, clarifying dialogue, tool calling, and refusal logic | **`[Used in Scenario 1]`** | `src/knowledge_base.py`, `src/calculator.py` |
| **`src/app.py`** | Streamlit dual-pane UI, sidebar profile state, and request routing | **`[Used in Scenario 1]`** | `src/knowledge_base.py`, `src/agent.py` |

### `src/knowledge_base.py` — Official Knowledge Retrieval (`data/`) `[Used in Scenario 1]`
* **Sole Responsibility:** Loading, indexing, and retrieving official **Kol Zchut** and **Ministry of Health** documents from `data/`.
* **What it provides:**
  * **Deterministic Keyword Search (for Right Pane):** Pure Python keyword/phrase matching that returns matching filenames, section headings, and verbatim excerpts without any AI involvement.
  * **Clause Retrieval / RAG (for Agent):** Ranked passage retrieval that returns relevant official clauses, source filenames, and metadata for specialist consultations and advanced diagnostic tests (MRI/CT).
* **Strict Boundaries:** Never calls an LLM, never performs financial calculations, and contains zero hardcoded policy thresholds.

### `src/calculator.py` — Deterministic Calculations `[Used in Scenario 1]`
* **Sole Responsibility:** Executing exact, repeatable Python calculations for health insurance reimbursements, annual consultation quotas, and diagnostic test co-payments.
* **What it provides:**
  * **Specialist Consultation Reimbursement Calculation:** Accepts user inputs (receipt amount, consultations already used this calendar year) alongside **policy parameters retrieved from `data/`** (reimbursement percentage, per-visit cap, annual consultation limit), verifies quota eligibility, and computes the exact payout and remaining quota.
  * **Advanced Diagnostic Test Co-Pay / Reimbursement Calculation:** Accepts test cost (if private/Shaban) and **policy parameters retrieved from `data/`** (fixed co-pay, percentage, or cap) to compute exact out-of-pocket cost or refund.
* **Strict Boundaries:** Stores **no** hardcoded percentages, caps, or HMO rules. It does not read `data/` directly and does not call an LLM; every policy parameter must be supplied explicitly by the caller.

### `src/agent.py` — AI Agent Logic `[Used in Scenario 1]`
* **Sole Responsibility:** Running the multi-turn conversational agent loop, grounding every claim in retrieved `data/` passages, asking clarifying questions, invoking deterministic calculation tools, and refusing to guess when evidence is absent.
* **What it provides:**
  * Analyzes the user's message alongside any policyholder profile fields passed from the UI.
  * Requests relevant official clauses from `src/knowledge_base.py`.
  * Identifies missing user details required by the retrieved rules (e.g., HMO, Shaban tier, arrangement vs. private doctor status, receipt amount, consultations already used) and asks concise clarifying questions.
  * Extracts the exact policy figures (percentages, caps, quotas, co-pays) exclusively from the retrieved `data/` excerpts and delegates arithmetic to `src/calculator.py` via tool calling.
  * Enforces strict scope and evidence boundaries: if the query is outside the two supported domains or `data/` lacks the required rule/figure, skips `src/calculator.py` and clearly informs the user what is missing.
* **Strict Boundaries:** Never performs math in LLM text, never reads `data/` files directly (always goes through `src/knowledge_base.py`), and has no Streamlit UI dependencies.

### `src/app.py` — User Interface `[Used in Scenario 1]`
* **Sole Responsibility:** Presenting the dual-pane Streamlit web interface, managing session state, and routing user actions to the backend modules.
* **What it provides:**
  * **Sidebar (Policyholder Profile):** Captures optional user context (HMO, supplemental tier, prior consultations used) stored in UI session state.
  * **Left Pane (Personal AI Assistant):** Displays the multi-turn conversation and sends user messages + profile context to `src/agent.py`.
  * **Right Pane (Deterministic Search):** Accepts keyword queries and sends them directly to `src/knowledge_base.py` to display verbatim clauses and source filenames with zero AI processing.
* **Strict Boundaries:** Contains no policy logic, no calculation formulas, and no LLM prompt/orchestration logic.

---

## 2. Module Usage Across Scenarios & Panes

| Flow | `src/app.py` | `src/agent.py` | `src/knowledge_base.py` | `src/calculator.py` |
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
    User["Policyholder"] -->|"1. Chat input + Profile"| UI["src/app.py (UI)"]
    User -.->|"Right Pane Keyword Query"| UI
    UI -.->|"Direct Search (No AI)"| KB["src/knowledge_base.py"]
    UI -->|"2. Message + History + Profile"| Agent["src/agent.py (AI Agent)"]
    Agent -->|"3. Query specialist rules"| KB
    KB -->|"4. Read official docs"| Data[("data/ (Kol Zchut & MoH)")]
    Data -->|"5. Raw document text"| KB
    KB -->|"6. Grounded clauses + citations"| Agent
    Agent -->|"7. Clarifying questions (if needed)"| UI
    UI -->|"8. User answers (HMO, tier, prior visits)"| Agent
    Agent -->|"9. Receipt + retrieved rate, cap, quota"| Calc["src/calculator.py (Calculator)"]
    Calc -->|"10. Exact payout + remaining quota"| Agent
    Agent -->|"11. Grounded answer + citations"| UI
    UI -->|"12. Rendered response"| User
```

### Detailed Step-by-Step Walkthrough (Scenario 1)

1. **User Input Capture (`src/app.py`):**
   The policyholder enters a specialist consultation question in the Left Pane chat (e.g., asking how much reimbursement they will get for a 1,200 ILS private orthopedic specialist visit), alongside any profile attributes already filled in the sidebar (HMO, Shaban tier, prior consultations used).
2. **UI-to-Agent Handoff (`src/app.py` → `src/agent.py`):**
   `src/app.py` appends the message to session chat history and passes the conversation history plus sidebar profile context to `src/agent.py`.
3. **Official Clause Retrieval (`src/agent.py` → `src/knowledge_base.py` → `data/`):**
   `src/agent.py` asks `src/knowledge_base.py` for official Kol Zchut and Ministry of Health clauses covering specialist doctor consultations / second opinions. `src/knowledge_base.py` reads from `data/` and returns the matching text passages along with source file citations.
4. **Gap Check & Clarifying Dialogue (`src/agent.py` → `src/app.py` → User):**
   Comparing the retrieved rules from `data/` against the user's message and sidebar context, `src/agent.py` identifies any missing required inputs (such as the user's HMO/Shaban tier, whether the specialist is an arrangement vs. private reimbursement doctor, or how many consultations were already used this calendar year). `src/agent.py` returns a clarifying question to `src/app.py`, which renders it to the user.
5. **Follow-Up Turn (`User` → `src/app.py` → `src/agent.py`):**
   The policyholder replies with the missing details. `src/app.py` forwards the updated conversation to `src/agent.py`, which confirms it now has both the user's inputs and the exact policy rules (percentage, per-visit cap, and annual quota) retrieved from `data/` via `src/knowledge_base.py`.
   *(If any required policy figure is absent from `data/`, `src/agent.py` stops here and reports what is missing rather than guessing.)*
6. **Deterministic Calculation (`src/agent.py` → `src/calculator.py`):**
   `src/agent.py` invokes the specialist reimbursement calculation tool in `src/calculator.py`, passing two distinct sets of arguments:
   * **User inputs:** receipt amount (1,200 ILS) and prior consultations used this year.
   * **Retrieved policy parameters from `data/`:** exact reimbursement percentage, per-visit cap, and annual consultation quota.
   `src/calculator.py` performs deterministic Python arithmetic and returns a structured result containing quota eligibility, the exact reimbursement amount, and remaining annual consultations.
7. **Grounded Response & Rendering (`src/agent.py` → `src/app.py` → User):**
   `src/agent.py` formats a clear explanation combining the exact numbers returned by `src/calculator.py`, the required claim submission documents specified in the `data/` passages, and explicit citations to the source files in `data/`. `src/app.py` renders this response in the Left Pane chat.
8. **Optional Verification in Right Pane (`User` → `src/app.py` → `src/knowledge_base.py`):**
   At any point, the policyholder can type keywords (such as the HMO or consultation term) into the Right Pane search box. `src/app.py` routes that query directly to `src/knowledge_base.py`'s deterministic keyword search—completely bypassing `src/agent.py` and `src/calculator.py`—to display the raw official clauses from `data/`.
