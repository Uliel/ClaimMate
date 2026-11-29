# ClaimMate AI: MVP

**Pain:** Policyholders in Israel struggle to navigate complex, fragmented regulations across the National Health Basket (Sal HaBriut) and HMO supplemental plans (Shaban) for specialist consultations and advanced diagnostic tests (such as MRI/CT), leading to missed reimbursements, unexpected co-pays, and inconsistent answers.

**Product:** A Hebrew-first (RTL) dual-pane health insurance rights assistant grounded strictly in official **Kol Zchut** and **Ministry of Health** documents stored in `data/`. It combines a deterministic keyword search engine for instant inspection of official clauses with a conversational AI agent that retrieves verified rules from `data/`, asks clarifying questions in Hebrew when policyholder details are missing, computes exact reimbursements or co-pays via deterministic Python tools (using only percentages and caps retrieved from `data/`, never hardcoded numbers), and refuses to guess when a topic or document is outside `data/`.

## MVP Scope: Two Health Insurance Tracks
1. **Specialist Doctor Consultations (התייעצות עם רופא מומחה / חוות דעת שנייה):** Checking eligibility, agreement vs. reimbursement tracks, and calculating exact reimbursement amounts based on official rules in `data/`.
2. **Advanced Diagnostic Tests (בדיקות אבחנתיות מתקדמות כגון MRI / CT):** Checking eligibility, referral/approval requirements, and co-payment or reimbursement terms based on official rules in `data/`.

| Feature | Technique |
| :--- | :--- |
| Searching keywords directly in official Kol Zchut and Ministry of Health files in `data/` | Ordinary Python code (no AI) |
| Retrieving official eligibility clauses, percentages, and caps from `data/` | RAG / document retrieval |
| Calculating exact consultation reimbursements, cap limits, and diagnostic co-pays using retrieved rules | Deterministic Python tool calling |
| Clarifying missing policyholder details (HMO, plan tier, receipt amount, referral status) and refusing out-of-scope queries | Agent loop / multi-turn dialogue |
| Displaying policyholder profile, direct keyword search, and AI chat in a Hebrew RTL dual-pane interface | Ordinary code (Streamlit) |
