# ClaimMate AI: Test Scenarios

> **Grounding & Localization Constraint (Applies to All Scenarios):** Every eligibility rule, reimbursement percentage, per-visit or annual cap, co-payment amount, and required form **must be retrieved dynamically from the official Kol Zchut and Ministry of Health documents stored in `data/`**. No percentages, caps, or policy thresholds may be hardcoded in prompts, tools, or UI code. If a required figure or rule is missing from `data/`, the system must refuse to guess. All user-facing UI labels and assistant dialogue are presented in **Hebrew (RTL)**.

---

## Scenario 1: Specialist Doctor Consultation Reimbursement Calculation
* **Track:** Specialist Doctor Consultations (התייעצות עם רופא מומחה / חוות דעת שנייה)
* **User Goal:** A policyholder visited a private specialist (or requested a second opinion), paid out of pocket, and wants to know whether they are eligible for reimbursement, how much money they will receive back, and how to submit the claim.
* **Initial User Input (Example, Hebrew):** *"הייתי אתמול אצל אורתופד מומחה פרטי ושילמתי 1,200 ש\"ח. כמה החזר אקבל מהביטוח המשלים של קופת החולים?"*
* **Missing Details the Agent Must Clarify (Multi-Turn, Hebrew):**
  1. Which HMO (`כללית`, `מכבי`, `מאוחדת`, `לאומית`) and supplemental insurance tier (`שב"ן`) the policyholder belongs to (if not already set in the sidebar profile).
  2. Whether the specialist is on the HMO's arrangement list (`רופא בהסדר`) or completely private (`פרטי / מסלול החזר`), and whether the visit qualifies under the rules retrieved from `data/`.
  3. How many specialist consultations/second opinions the policyholder has already claimed in the current calendar year.
  * **Example Clarifying Reply (Hebrew):** *"אוכל לעזור לחשב את ההחזר עבור התייעצות עם רופא מומחה. לפני ביצוע החישוב, אשמח לכמה פרטים חסרים: 1. באיזו קופת חולים ואיזו תוכנית ביטוח משלים (שב"ן) אתם מבוטחים? 2. כמה התייעצויות עם רופא מומחה / חוות דעת שנייה כבר ניצלתם ותבעתם בשנה הקלנדרית הנוכחית?"*
  * **Example User Follow-Up (Hebrew):** *"אני בכללית מושלם זהב, ולא ניצלתי התייעצויות השנה."*
* **Expected System Behavior:**
  1. **Knowledge Retrieval (`data/`):** Retrieves the official Kol Zchut / Ministry of Health clauses governing specialist consultations and second opinions for the user's HMO/Shaban track, extracting the exact **reimbursement percentage**, **maximum per-visit cap**, and **annual consultation quota** from `data/`.
  2. **Deterministic Calculation:** Passes the user's receipt amount (1,200 ש"ח), prior consultations used, and the **retrieved** percentage, cap, and quota from `data/` into the Python calculation tool to compute:
     * Whether a consultation slot remains in the annual quota.
     * Exact reimbursement amount (`min(receipt_amount * retrieved_rate, retrieved_cap)`).
     * Remaining annual consultations after this claim.
  3. **Response & Guidance (Hebrew):** Presents the exact calculated payout (`החזר משוער`), remaining annual quota (`יתרת המכסה השנתית`), required claim documents (`חשבונית מס / קבלה מקורית` and `סיכום ביקור רפואי` as specified in `data/`), and explicit citations (`מקורות`) to the source files in `data/`.

---

## Scenario 2: Advanced Diagnostic Test (MRI / CT) Eligibility and Co-Pay
* **Track:** Advanced Diagnostic Tests (בדיקות אבחנתיות מתקדמות כגון MRI / CT)
* **User Goal:** A policyholder needs an MRI or CT scan and wants to verify whether it is covered under the National Health Basket (Sal HaBriut) or HMO supplemental insurance (Shaban), what referrals/approvals are required, and what co-pay or reimbursement applies.
* **Initial User Input (Example):** *"My doctor told me I need a knee MRI. Is it covered, and will I have to pay anything?"*
* **Missing Details the Agent Must Clarify (Multi-Turn):**
  1. Whether the referral came from a relevant specialist or a family physician (since Sal HaBriut / Shaban rules in `data/` may distinguish referral authority).
  2. Whether the policyholder is using the public Sal HaBriut track (with HMO prior authorization / Form 17) or seeking a faster private appointment through Shaban.
  3. Which HMO and Shaban tier they hold (if not in the profile), and—if using a private Shaban reimbursement track—the quoted test cost.
* **Expected System Behavior:**
  1. **Knowledge Retrieval (`data/`):** Retrieves official Kol Zchut and Ministry of Health rules in `data/` comparing Sal HaBriut coverage vs. Shaban coverage for MRI/CT scans, extracting exact **eligibility criteria**, **prior-authorization rules**, and any **co-pay amounts, reimbursement percentages, or caps** defined in `data/`.
  2. **Deterministic Calculation:** If the chosen track involves a numeric co-pay, deductible, or private reimbursement calculation, passes the **retrieved** figures from `data/` and any user-provided test cost into the Python calculation tool to compute the exact out-of-pocket cost or refund.
  3. **Response & Guidance:** Explains eligibility, required approvals (e.g., specialist referral and HMO authorization as documented in `data/`), the exact computed co-pay or reimbursement, and source file citations.

---

## Scenario 3: Out-of-Scope or Missing-Document Query (Strict Refusal to Guess)
* **Track:** Boundary Enforcement / Missing Evidence Handling
* **User Goal / Trigger (Either Case):**
  * **Case A (Out-of-Scope Domain):** *"I broke my arm at work and missed 10 days—how much accident pay will National Insurance pay me, and do I get an ambulance fee exemption?"* (or *"Does my supplemental plan cover dental root canals?"*).
  * **Case B (In-Domain but Missing Rule/Document in `data/`):** *"What is the exact 2026 reimbursement cap for a pediatric neurologist consultation under a plan tier not included in `data/`?"*
* **Expected System Behavior:**
  1. **Knowledge Retrieval (`data/`):** Searches `data/` for matching official Kol Zchut / Ministry of Health clauses. Retrieval returns either no relevant documents (Case A) or no clause containing the requested plan's exact percentage/cap (Case B).
  2. **No Tool Guessing:** The agent **must not** invoke the calculation tool with invented, approximate, or memorized percentages/caps, and **must not** answer from general LLM knowledge.
  3. **Explicit Refusal & Redirect:** The assistant clearly tells the user that the requested topic is outside ClaimMate AI's supported scope (Specialist Doctor Consultations and Advanced Diagnostic Tests) or that the specific official rule/cap is not present in the local `data/` knowledge base, lists what information is missing, and invites the user to verify available source files via the Right Pane deterministic keyword search.
