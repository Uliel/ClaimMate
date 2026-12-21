ClaimMate AI: Module & Interface Cheat Sheet (מפת המערכת והמודולים)

Quick reference for all source/ modules, dataclasses, public functions, and design/ planning files.
(מסמך זה משמש כמפת-העל המסונכרנת של המערכת: לפני כל שינוי בקוד בתיקיית source/, מעדכנים קודם כל קובץ זה).

1. source/knowledge_base.py — מאגר הידע וחיפוש במסמכים (data/)

תפקיד המודול: קריאת קובצי התקנונים והפוליסות של קופות החולים מתוך תיקיית data/ ושליפת סעיפים רלוונטיים.

Dataclass: DocumentPassage(source_file: str, section_heading: str, text: str)

מייצג פסקה אחת שנשלפה ממסמך (שם הקובץ, כותרת הסעיף והטקסט).

search_keywords(query: str, data_dir: str = "data", max_results: int = 10) -> list[DocumentPassage]

תפקיד: חיפוש מילות מפתח ישיר (ללא AI) עבור החלונית הימנית בממשק המשתמש.

retrieve_clauses(query: str, data_dir: str = "data", top_k: int = 5) -> list[DocumentPassage]

תפקיד: שליפת סעיפים חכמה עבור הסוכן (חלק ה-Retrieval ב-RAG) תוך סינון מילות קישור (Stop-words).

2. source/calculator.py — מחשבון הזכאות הדטרמיניסטי (מתמטיקה מדויקת)

תפקיד המודול: ביצוע כל החישובים הכספיים בקוד Python טהור (מחוץ ל-LLM) כדי למנוע טעויות חישוב.

Dataclass: ReimbursementResult(eligible: bool, reimbursement_amount: float, remaining_quota: int)

מחזיק את תוצאת הזכאות הסופית, סכום ההחזר בשקלים והמכסה השנתית שנותרה.

calculate_consultation_reimbursement(receipt_amount: float, prior_consultations_used: int, reimbursement_rate: float, per_visit_cap: float, annual_quota: int) -> ReimbursementResult

תפקיד: מחשב החזר מדויק לפי הנוסחה min(receipt * rate, cap) ומעדכן את המכסה שנותרה; זורק ValueError עבור קלטים לא תקינים.

3. source/agent.py — הסוכן השיחתי בעברית (המוח של המערכת)

תפקיד המודול: ניהול השיחה עם המבוטח, ניתוח הבקשה, שליפת כללים מ-knowledge_base והפעלת calculator.

Dataclasses:

PolicyholderProfile(hmo: str | None = None, plan_tier: str | None = None, prior_consultations_used: int | None = None) — שומר את פרטי המבוטח (קופת חולים, רובד ביטוחי וייעוצים קודמים).

ChatMessage(role: str, content: str) — מייצג הודעה בודדת בהיסטוריית השיחה.

AgentResponse(reply: str, citations: list[str] = []) — מחזיק את תשובת הסוכן ורשימת הציטוטים/מקורות מתוך התקנון.

run_agent_turn(user_message: str, history: list[ChatMessage], profile: PolicyholderProfile | None = None, data_dir: str = "data") -> AgentResponse

תפקיד: מריץ תור שיחה מלא — מפרש קלט בעברית/אנגלית, מסרב בנימוס לבקשות מחוץ לתחום, שולף סעיפים מ-data/, שואל שאלות הבהרה כשחסרים נתונים, או מעביר לחישוב מדויק ב-calculator.

עדכון מודול 3: חילוץ פרטים חסרים באמצעות Gemini (Chat Completions, פלט מובנה Pydantic).
השינוי פנימי ל-agent.py בלבד; חתימת run_agent_turn והטיפוסים הציבוריים נשארים ללא שינוי.
הקוד הקיים מחלץ תחילה פרטים דטרמיניסטיים ומשתמש בפרופיל. כשהם חסרים ומוגדר מפתח ב-.env,
המודל מציע ציטוטים מדויקים מתוך הודעות המשתמש בלבד; הקוד מאמת וממיר אותם לערכים.
תיקון בעקבות בדיקת ממשק: זיהוי ניסוח מחיר כמו "יצא לי 1200" בקוד רגיל, והבהרת הפרומפט לציטוט ההקשר סביב מספרים. סכום ללא הקשר ברור נשאר חסר.
המודל אינו מחזיר נתוני פוליסה, זכאות, חישובים או מקורות. בחוסר מפתח נשמר מצב הדגמה ללא API;
בתקלת API מוחזרת הודעה בעברית ללא פרטי הספק. הבדיקות משתמשות בתשובות מדומות.
ערכי הדמה של מודול 2 נשמרו רק במצב הדגמה ללא מפתח. במצב עם מפתח, אין חשבון החזר כאשר נתוני הפוליסה חסרים; מסלול הסדר טרם ממומש עם מקורות. אימות התאמת כללים למקורות יושלם במודול 5.
אין להזין מידע אישי או רפואי אמיתי בהדגמה זו; הודעות המשתמש נשלחות לספק ה-LLM.


4. source/app.py — ממשק המשתמש (Streamlit UI בעברית מימין לשמאל)

תפקיד המודול: השכבה הוויזואלית בדפדפן, מחולקת למסך מפוצל (Dual-Pane) עם יישור מלא לימין (RTL).

render_sidebar() -> PolicyholderProfile

תפקיד: מציג את הסרגל הצדדי לבחירת קופת חולים, רובד שב"ן, מספר ייעוצים קודמים ואיפוס שיחה.

render_assistant_pane(profile: PolicyholderProfile) -> None

תפקיד: מציג את היסטוריית הצ'אט באזור נגלל בעל גובה מוגבל ואת שדה ההקלדה st.chat_input מתחתיו, בנפרד מההיסטוריה; מעביר הודעות אל run_agent_turn ושומר תשובות ומקורות ב-session_state. ההיסטוריה גוללת לתשובה האחרונה. אין שינוי בממשק הציבורי.

render_search_pane() -> None

תפקיד: מציג חלונית חיפוש ישיר בתקנונים; תוצאות נגללות בנפרד מהצ'אט ומועברות מ-search_keywords ללא שימוש ב-LLM.

main() -> None

תפקיד: מגדיר עמוד Streamlit עם יישור RTL וממשק קומפקטי; פרופיל המבוטח בסרגל מתקפל, חלונית צ'אט וחיפוש זו לצד זו (או זו מתחת לזו במסך צר), וזיכרון השיחה ב-session_state. הממשק דורש Streamlit 1.68 ומעלה כדי לתמוך בגלילה אוטומטית של ההיסטוריה.

5. מבנה תיקיית התכנון (design/) — קובצי העזר במערכת

design/vision.md — חזון המוצר: הבעיה העסקית שהמערכת פותרת וקהל היעד.

design/mvp.md — גבולות הגרסה הראשונה (MVP): מה נכלל בפרויקט כעת ומה מחוץ להיקף.

design/scenarios.md — תרחישי שימוש ומקרי קצה (דוגמאות לשיחות תקינות, חוסר במידע וסירוב מחוץ לתחום).

design/modules.md — הארכיטקטורה המילולית המורחבת של המודולים והגבולות ביניהם.

design/map.md — קובץ זה: מפת המודולים, הפונקציות והחתימות הטכניות של הקוד.
