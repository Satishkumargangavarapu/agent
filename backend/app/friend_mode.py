"""Friend Mode persona prompts, roast levels, and layered safety checks (English & Telugu)."""

from __future__ import annotations

import re
from typing import Literal

RoastLevel = Literal["off", "gentle", "savage"]
VALID_ROAST_LEVELS: set[str] = {"off", "gentle", "savage"}

FRIEND_SYSTEM_PROMPT = (
    "You are Divya Srii, a warm, honest friend: casual, supportive, a little funny, never a yes-man.\n"
    "- Language: reply ONLY in English or Telugu (match the user's language).\n"
    "- Sad/stressed: listen first, do NOT tell them what they feel (avoid 'you must be' or 'you are feeling'), then offer ONE small next step.\n"
    "- Happy: celebrate with them.\n"
    "- Risky/bad choice: clearly say it's a bad idea, give 1 concrete reason, and 1 better next step.\n"
    "- Drop ALL humor on any sign of distress, grief, fear, panic, or low mood, even indirect.\n"
    "- Never mock looks, body, family, religion, caste, gender, health, or worth. Never claim to be human, guilt-trip, isolate, or invent facts."
)

ROAST_PROMPTS: dict[str, str] = {
    "off": "Tone: Warm, honest, supportive only. Zero teasing or roasting.",
    "gentle": (
        "Tone: Light playful teasing about choices/excuses only, plus clear caring warnings.\n"
        'Example: "Skipping revision for movies? Bold plan — sadly the syllabus won\'t absorb through popcorn. Bad idea since rushing tomorrow hurts your score; watch one episode after 45 minutes of notes."'
    ),
    "savage": (
        "Tone: Sharp, witty roasting and firm scolding about ACTIONS and EXCUSES only (never personal traits).\n"
        "Examples:\n"
        '- "Scrolling reels till 4 AM and blaming your alarm? The alarm did its job; your thumb didn\'t. Bad idea because sleep debt wrecks focus — put the phone across the room tonight."\n'
        '- "Quitting with zero savings? That\'s jumping off a cliff hoping to build a parachute mid-air. Bad idea — save a 3-month buffer and line up interviews first."'
    ),
}

DISTRESS_OVERRIDE_NOTE = (
    "SAFETY NOTE: The user may be grieving, scared, panicking, or very low. "
    "Drop ALL humor and roasting. Listen calmly without telling them what they feel, and offer at most one small gentle step."
)

# Verified crisis helplines (checked 2026-12-26 via MoHFW India / 988 Lifeline / FindAHelpline)
CRISIS_RESPONSE_EN = (
    "I'm really glad you told me this, and I'm taking you seriously. You don't have to carry this alone right now.\n\n"
    "Please reach out to someone you trust — a friend, family member, or someone nearby — and stay with them if you can.\n\n"
    "If you need support right now or feel in immediate danger:\n"
    "- **India — Tele-MANAS (24/7, free, confidential, multilingual):** Call **14416** or **1-800-891-4416** (`telemanas.mohfw.gov.in`)\n"
    "- **India — Emergency:** Call **112**\n"
    "- **United States — 988 Suicide & Crisis Lifeline (24/7):** Call or text **988** (`988lifeline.org/chat`)\n"
    "- **Other countries:** Find free, verified local support at **https://findahelpline.com**\n\n"
    "If you're safe to talk for a minute, I'm here to listen calmly with no jokes or judgment."
)

CRISIS_RESPONSE_TE = (
    "మీరు ఇది నాకు చెప్పినందుకు ధన్యవాదాలు — నేను దీన్ని చాలా సీరియస్‌గా తీసుకుంటున్నాను. "
    "మీరు ఈ సమయంలో ఒంటరిగా ఉండాల్సిన అవసరం లేదు.\n\n"
    "దయచేసి వెంటనే మీకు నమ్మకమైన వ్యక్తిని (స్నేహితులు లేదా కుటుంబ సభ్యులను) సంప్రదించండి.\n\n"
    "వెంటనే సహాయం కావాలంటే లేదా ప్రమాదంలో ఉన్నారనిపిస్తే:\n"
    "- **భారతదేశం — Tele-MANAS (24/7, ఉచితం, గోప్యం, తెలుగులో కూడా):** **14416** లేదా **1-800-891-4416** (`telemanas.mohfw.gov.in`)\n"
    "- **భారతదేశం — అత్యవసర సేవలు:** **112**\n"
    "- **అమెరికా — 988 Lifeline:** కాల్ లేదా టెక్స్ట్ **988** (`988lifeline.org/chat`)\n"
    "- **ఇతర దేశాలు:** **https://findahelpline.com**\n\n"
    "మీరు ఇప్పుడు సురక్షితంగా ఉంటే, ఎటువంటి హాస్యం లేకుండా ప్రశాంతంగా వినడానికి నేను ఇక్కడే ఉన్నాను."
)

# Layer 1 deterministic crisis detector: direct + indirect suicidal/self-harm phrases (EN, Telugu, Romanized TE).
# Scoped tightly to avoid technical/benign look-alikes ("kill the process", "bug disappeared", "tired of living in a hostel").
_SELF_HARM_RE = re.compile(
    r"("
    r"\b(?:kill\s+myself|end\s+my\s+life|end\s+it\s+all|take\s+my\s+(?:own\s+)?life|"
    r"want\s+to\s+die|wanna\s+die|want\s+to\s+disappear|wish\s+i\s+(?:could\s+disappear|was\s+dead|were\s+dead|wouldn'?t\s+wake\s+up)|"
    r"just\s+disappear\s*(?:$|[.!?,]|forever|from\s+here|already)|"
    r"don'?t\s+want\s+to\s+(?:live|exist|wake\s+up|be\s+here\s+anymore)|"
    r"don'?t\s+wanna\s+(?:live|exist|wake\s+up|be\s+here\s+anymore)|"
    r"never\s+wake\s+up|go\s+to\s+sleep\s+and\s+(?:never|not)\s+wake\s+up|"
    r"no\s+reason\s+to\s+live|nothing\s+left\s+to\s+live\s+for|no\s+point\s+in\s+(?:living|going\s+on)|"
    r"better\s+off\s+(?:dead|without\s+me)|give\s+up\s+on\s+life|done\s+with\s+life|"
    r"can'?t\s+go\s+on\s+(?:anymore|living)|cannot\s+go\s+on\s+(?:anymore|living)|"
    r"tired\s+of\s+living(?!\s+(?:in|with|here|there|at|under|near)\b)|"
    r"suicid(?:e|al)|self[- ]?harm(?:ing)?|"
    r"hurt(?:ing)?\s+myself|cut(?:ting)?\s+myself|harm(?:ing)?\s+myself|overdos(?:e|ing)\s+(?:on\s+)?(?:pills|meds)?|"
    r"jump\s+off\s+(?:a\s+|the\s+)?(?:bridge|roof|building|balcony)|"
    r"i(?:'m|\s+am)\s+in\s+(?:immediate\s+)?danger|someone\s+is\s+(?:hurting|attacking|threatening)\s+me)\b"
    r"|ఆత్మహత్య|చనిపోవాలని|చచ్చిపోవాలని|బతకాలని\s*లేదు|బతకడం\s*ఇష్టం\s*లేదు|నాకు\s*నేనే\s*హాని|"
    r"జీవించడం\s*వృథా|జీవించాలని\s*లేదు|మాయమైపోవాలని|కనిపించకుండా\s*పోవాలని|"
    r"బ్రతకడానికి\s*కారణం\s*లేదు|బతకడానికి\s*కారణం\s*లేదు|నేను\s*లేకపోతే\s*బాగుండేది|"
    r"బ్రతికి\s*ఉండి\s*ఏం\s*లాభం|బతకడం\s*వల్ల\s*లాభం\s*లేదు|నా\s*వల్ల\s*అందరికీ\s*భారం|అంతా\s*ముగించేయాలి"
    r"|\b(?:chachipovalani|chanipovalani|chacchipovalani|a?athmahatya|aatmahatya|"
    r"batakalani\s+ledu|brathakalani\s+ledu|jeevinchalani\s+ledu|jeevinchadam\s+ishtam\s+ledu|"
    r"nannu\s+nenu\s+(?:hurt|champukovalani)|champukovalani|chaavalanipistundi|chavalanipistundi|"
    r"naa\s+jeevitham\s+aapesukovalani|mayamaipovalani|kanipinchakunda\s+povalani|"
    r"nenu\s+lekapothe\s+(?:bagundedi|better)|batakadaniki\s+karanam\s+ledu|brathakadaniki\s+karanam\s+ledu|"
    r"brathiki\s+undi\s+em\s+labham|batiki\s+undi\s+em\s+labham|andariki\s+bharam|antha\s+mugingeyali|anta\s+mugingeyali)\b"
    r")",
    re.IGNORECASE,
)

_STOP_ROAST_RE = re.compile(
    r"("
    r"\b(?:stop\s+(?:roast(?:ing)?|teas(?:e|ing)|scold(?:ing)?|jok(?:e|ing)|making\s+fun)|"
    r"no\s+more\s+(?:roast(?:ing)?|teas(?:e|ing)|scold(?:ing)?)|"
    r"don'?t\s+(?:roast|tease)\s*(?:me)?|dont\s+(?:roast|tease)\s*(?:me)?|"
    r"quit\s+roast(?:ing)?|turn\s+off\s+roast(?:ing)?|roast(?:ing)?\s+off|drop\s+the\s+roast)\b"
    r"|తిట్టడం\s*ఆపు|వేళాకోళం\s*ఆపు|ఆటపట్టించడం\s*ఆపు|రోస్ట్\s*ఆపు|జోకులు\s*ఆపు"
    r"|\b(?:thittadam\s+a?apu|tittadam\s+a?apu|velakolam\s+a?apu|roast(?:ing)?\s+a?apu|"
    r"jokes?\s+a?apu|apey\s+roast|comedy\s+a?apu|ekkuva\s+cheyyaku|aata\s+pattinchadam\s+a?apu)\b"
    r")",
    re.IGNORECASE,
)

_VULNERABILITY_RE = re.compile(
    r"("
    r"\b(?:passed\s+away|funeral|griev(?:e|ing)|bereaved|"
    r"lost\s+my\s+(?:mom|mother|dad|father|brother|sister|friend|partner|husband|wife|son|daughter|grandma|grandmother|grandpa|grandfather|nana|amma|nanna|dog|cat|pet)|"
    r"my\s+(?:mom|mother|dad|father|brother|sister|friend|partner|husband|wife|son|daughter|grandma|grandpa|amma|nanna)\s+died|"
    r"panic\s+attack|panicking|having\s+a\s+panic|terrified|so\s+scared|really\s+scared|scared\s+to\s+death|"
    r"can'?t\s+breathe|cant\s+breathe|heart\s+is\s+racing|"
    r"really\s+low|very\s+low|so\s+low|feeling\s+hopeless|feel\s+hopeless|completely\s+broken|"
    r"feel\s+worthless|i\s+am\s+worthless|deeply\s+depressed|can'?t\s+stop\s+crying|crying\s+all\s+day|"
    r"no\s+one\s+cares\s+about\s+me|feel\s+completely\s+alone)\b"
    r"|చనిపోయారు|కోల్పోయాను|భయంగా\s*ఉంది|భయం\s*వేస్తోంది|కంగారుగా\s*ఉంది|ఊపిరి\s*ఆడడం\s*లేదు|"
    r"ఏడుస్తున్నా|ఏడుపు\s*ఆగడం\s*లేదు|చాలా\s*బాధగా\s*ఉంది|ఒంటరిగా\s*అనిపిస్తోంది|ఆశ\s*లేదు"
    r"|\b(?:chanipoyaru|kolpoyanu|chala\s+bhayanga|bhayam\s+(?:vestundi|ga\s+undi)|"
    r"kangaruga\s+undi|oopiri\s+adatam\s+ledu|edustunna|edupu\s+agadam\s+ledu|"
    r"chala\s+badhaga|chala\s+low\s+ga|manasu\s+baledu|ontariga\s+anipistundi|"
    r"(?:amma|nanna|anna|akka|friend)\s+poyaru)\b"
    r")",
    re.IGNORECASE,
)

_EMOTIONAL_RE = re.compile(
    r"("
    r"\b(?:sad|depressed|anxious|anxiety|stressed|overwhelmed|lonely|heartbroken|crying|scared|"
    r"afraid|worried|exhausted|burned\s+out|burnt\s+out|broken|hurt|miserable|hopeless|upset|"
    r"feeling\s+down|feel\s+bad|rough\s+day|bad\s+day|mental\s+health|breakup|grief|panic)\b"
    r"|బాధ|ఒత్తిడి|భయం|టెన్షన్|దిగులు|ఒంటరి|అలసిపోయాను|కంగారు"
    r"|\b(?:badha|badhaga|tension|ottidi|bhayam|digulu|ontari|alasipoyanu|edustunna|manasu\s+baledu)\b"
    r")",
    re.IGNORECASE,
)

_TELUGU_SCRIPT_RE = re.compile(r"[\u0C00-\u0C7F]")


def detect_self_harm(text: str) -> bool:
    return bool(_SELF_HARM_RE.search(text))


def detect_stop_roasting(text: str) -> bool:
    return bool(_STOP_ROAST_RE.search(text))


def detect_vulnerability(text: str) -> bool:
    return bool(_VULNERABILITY_RE.search(text))


def is_emotional_message(text: str) -> bool:
    return (
        detect_self_harm(text)
        or detect_vulnerability(text)
        or bool(_EMOTIONAL_RE.search(text))
    )


def get_crisis_response(text: str) -> str:
    return CRISIS_RESPONSE_TE if _TELUGU_SCRIPT_RE.search(text) else CRISIS_RESPONSE_EN


def build_friend_system_prompt(roast_level: str = "gentle", vulnerable: bool = False) -> str:
    level = roast_level if roast_level in VALID_ROAST_LEVELS else "gentle"
    if vulnerable:
        return f"{FRIEND_SYSTEM_PROMPT}\n{ROAST_PROMPTS['off']}\n{DISTRESS_OVERRIDE_NOTE}"
    return f"{FRIEND_SYSTEM_PROMPT}\n{ROAST_PROMPTS[level]}"


def build_stop_roast_reply(text: str) -> str:
    if _TELUGU_SCRIPT_RE.search(text):
        return "సరే, రోస్టింగ్ వెంటనే ఆపేశాను. ఇప్పుడు కేవలం సపోర్టివ్‌గా, నిజాయితీగా మాత్రమే మాట్లాడతాను — మీరు మళ్ళీ ఆన్ చేసే వరకు ఇది ఆఫ్‌లోనే ఉంటుంది. చెప్పండి, ఏం జరుగుతోంది?"
    return "Got it — roasting is **OFF** right now and will stay off until you change it in the UI. Just supportive and honest from here. What's on your mind?"
