"""Grounded ICDR + KG Hospital clinical severity management protocols (Grades 0–4).

Source: PWA_BACKEND_INTEGRATION_SPEC.md §4.3 (derived from KG Hospital Field Report).
"""

from typing import Dict, List, TypedDict


class LocalizedProtocol(TypedDict):
    summary: str
    severity_explanation: str
    precautions: List[str]
    referral_window: str


class GradeProtocol(TypedDict):
    grade: int
    class_name: str
    referable: bool
    urgency: str
    en: LocalizedProtocol
    ta: LocalizedProtocol


CLASS_NAMES: Dict[int, str] = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}

CLINICAL_DISCLAIMER = (
    "Screening & Triage Support Only — Not a Replacement for Ophthalmologist Diagnosis."
)

SEVERITY_PROTOCOLS: Dict[int, GradeProtocol] = {
    0: {
        "grade": 0,
        "class_name": "No DR",
        "referable": False,
        "urgency": "routine",
        "en": {
            "summary": "No Diabetic Retinopathy detected. Continue routine annual retinal screening and metabolic care.",
            "severity_explanation": (
                "Grade 0 (No DR): No definite diabetic microaneurysms, hemorrhages, or exudates "
                "detected on the screened retinal field."
            ),
            "precautions": [
                "Schedule a routine annual dilated retinal screening.",
                "Maintain glycemic (HbA1c), blood pressure, and lipid targets with your physician.",
                "Seek prompt evaluation if sudden blur, floaters, or dark spots occur.",
            ],
            "referral_window": "Routine annual retinal screening (12 months)",
        },
        "ta": {
            "summary": "நீரிழிவு விழித்திரை பாதிப்பு (DR) கண்டறியப்படவில்லை. வழக்கமான வருடாந்திர பரிசோதனையை தொடரவும்.",
            "severity_explanation": (
                "நிலை 0 (No DR): இரத்தக் கசிவு அல்லது நுண்ணிய நாள மாற்றங்கள் கண்டறியப்படவில்லை."
            ),
            "precautions": [
                "வருடத்திற்கு ஒருமுறை வழக்கமான விழித்திரை பரிசோதனை செய்துகொள்ளவும்.",
                "சர்க்கரை (HbA1c), இரத்த அழுத்தம் மற்றும் கொழுப்பு அளவைக் கட்டுக்குள் வைக்கவும்.",
                "திடீர் பார்வை மங்கல் அல்லது கரும்புள்ளிகள் தோன்றினால் மருத்துவரை அணுகவும்.",
            ],
            "referral_window": "வழக்கமான வருடாந்திர பரிசோதனை (12 மாதங்கள்)",
        },
    },
    1: {
        "grade": 1,
        "class_name": "Mild NPDR",
        "referable": False,
        "urgency": "non_urgent",
        "en": {
            "summary": "Mild NPDR suspected. Non-urgent metabolic optimization with repeat screening in 6–12 months.",
            "severity_explanation": (
                "Grade 1 (Mild NPDR): Early microvascular changes (such as microaneurysms) may be present. "
                "Strict glycemic and blood pressure control lowers progression risk."
            ),
            "precautions": [
                "Repeat retinal screening in 6–12 months to monitor for progression.",
                "Optimize HbA1c, blood pressure, and cholesterol with your treating physician.",
                "Report any new visual distortion or worsening blur immediately.",
            ],
            "referral_window": "Repeat screening in 6–12 months (non-urgent)",
        },
        "ta": {
            "summary": "லேசான நீரிழிவு விழித்திரை பாதிப்பு (Mild NPDR) இருக்கலாம். 6–12 மாதங்களில் மீண்டும் பரிசோதிக்கவும்.",
            "severity_explanation": (
                "நிலை 1 (Mild NPDR): ஆரம்ப நிலை நுண்ணிய நாள மாற்றங்கள் இருக்கலாம். "
                "சர்க்கரை மற்றும் இரத்த அழுத்தக் கட்டுப்பாடு மிக அவசியம்."
            ),
            "precautions": [
                "6–12 மாதங்களில் மீண்டும் விழித்திரை பரிசோதனை செய்துகொள்ளவும்.",
                "HbA1c, இரத்த அழுத்தம் மற்றும் கொழுப்பு அளவைச் சீராக வைத்திருக்கவும்.",
                "புதிய பார்வை நெளிவு அல்லது மங்கல் தோன்றினால் கண் மருத்துவரைச் சந்திக்கவும்.",
            ],
            "referral_window": "6–12 மாதங்களில் மறு பரிசோதனை (அவசரமற்றது)",
        },
    },
    2: {
        "grade": 2,
        "class_name": "Moderate NPDR",
        "referable": True,
        "urgency": "referable",
        "en": {
            "summary": "Moderate NPDR flagged — Referable DR. Schedule an ophthalmologist evaluation within 4–6 weeks.",
            "severity_explanation": (
                "Grade 2 (Moderate NPDR): Findings exceed mild NPDR. Per ophthalmology referral protocol, "
                "specialist assessment with OCT is required to rule out diabetic macular edema, "
                "alongside conservative metabolic management and 4–6 month specialist follow-up."
            ),
            "precautions": [
                "Arrange an ophthalmologist examination within 4–6 weeks (dilated exam + OCT).",
                "Adhere strictly to diabetes, blood pressure, and lipid medications.",
                "Do not delay evaluation even if vision feels normal — early DR is often asymptomatic.",
            ],
            "referral_window": "Referable DR — Ophthalmologist evaluation within 4–6 weeks",
        },
        "ta": {
            "summary": "மிதமான நீரிழிவு விழித்திரை பாதிப்பு (Moderate NPDR) — பரிந்துரைக்கப்படும் நிலை. 4–6 வாரங்களுக்குள் கண் மருத்துவரை அணுகவும்.",
            "severity_explanation": (
                "நிலை 2 (Moderate NPDR): OCT பரிசோதனை மற்றும் கண் மருத்துவர் மதிப்பீடு அவசியம்; "
                "மேலும் 4–6 மாத நிபுணர் கண்காணிப்பு தேவைப்படும்."
            ),
            "precautions": [
                "4–6 வாரங்களுக்குள் கண் மருத்துவரைச் சந்தித்து OCT பரிசோதனை செய்யவும்.",
                "சர்க்கரை மற்றும் இரத்த அழுத்த மருந்துகளை தவறாமல் எடுத்துக்கொள்ளவும்.",
                "பார்வை தெளிவாக இருந்தாலும் பரிசோதனையை தள்ளிப்போட வேண்டாம்.",
            ],
            "referral_window": "பரிந்துரைக்கப்படும் DR — 4–6 வாரங்களுக்குள் கண் மருத்துவர் பரிசோதனை",
        },
    },
    3: {
        "grade": 3,
        "class_name": "Severe NPDR",
        "referable": True,
        "urgency": "urgent_vtdr",
        "en": {
            "summary": "Severe NPDR flagged — Urgent Referable DR (VTDR). Refer to an ophthalmologist within 1–2 weeks.",
            "severity_explanation": (
                "Grade 3 (Severe NPDR): Vision-threatening diabetic retinopathy risk is elevated. "
                "Urgent specialist assessment is required for potential pan-retinal laser "
                "photocoagulation and OCT evaluation."
            ),
            "precautions": [
                "Arrange urgent ophthalmologist referral within 1–2 weeks.",
                "Bring this screening summary, HbA1c, and blood pressure records to the specialist.",
                "Seek immediate emergency eye care for sudden blur, dark curtain, or flashes.",
            ],
            "referral_window": "Urgent Referable DR (VTDR) — Ophthalmologist referral within 1–2 weeks",
        },
        "ta": {
            "summary": "தீவிரமான நீரிழிவு விழித்திரை பாதிப்பு (Severe NPDR) — அவசரப் பரிந்துரை (VTDR). 1–2 வாரங்களுக்குள் கண் மருத்துவரை அணுகவும்.",
            "severity_explanation": (
                "நிலை 3 (Severe NPDR): பார்வையை பாதிக்கும் அபாயம் அதிகம். "
                "லேசர் சிகிச்சை மற்றும் OCT மதிப்பீட்டிற்கு அவசர நிபுணர் பரிசோதனை தேவை."
            ),
            "precautions": [
                "1–2 வாரங்களுக்குள் அவசரமாக கண் மருத்துவரைச் சந்திக்கவும்.",
                "இந்த அறிக்கை மற்றும் HbA1c, இரத்த அழுத்த பதிவுகளை எடுத்துச் செல்லவும்.",
                "திடீர் பார்வை குறைபாடு அல்லது கரும் திரை தோன்றினால் உடனே அவசர சிகிச்சை பெறவும்.",
            ],
            "referral_window": "அவசர VTDR — 1–2 வாரங்களுக்குள் கண் மருத்துவர் பரிந்துரை",
        },
    },
    4: {
        "grade": 4,
        "class_name": "Proliferative DR",
        "referable": True,
        "urgency": "emergency_vtdr",
        "en": {
            "summary": "Proliferative DR flagged — Immediate Emergency Referral (VTDR). Vitreoretinal review within 24–72 hours.",
            "severity_explanation": (
                "Grade 4 (Proliferative DR): Severe vision-threatening stage with risk of vitreous "
                "hemorrhage or retinal detachment. Urgent vitreoretinal specialist evaluation for "
                "laser, anti-VEGF, or vitrectomy is required."
            ),
            "precautions": [
                "Refer immediately to a vitreoretinal specialist within 24–72 hours.",
                "Avoid heavy lifting, straining, or vigorous exertion pending specialist evaluation.",
                "Present directly to an eye emergency unit for sudden floaters, haze, or vision loss.",
            ],
            "referral_window": "Emergency VTDR — Vitreoretinal specialist within 24–72 hours",
        },
        "ta": {
            "summary": "முற்றிய நீரிழிவு விழித்திரை பாதிப்பு (PDR) — உடனடி அவசரப் பரிந்துரை (VTDR). 24–72 மணி நேரத்திற்குள் விழித்திரை நிபுணரை அணுகவும்.",
            "severity_explanation": (
                "நிலை 4 (PDR): இரத்தக் கசிவு அல்லது விழித்திரை விலகல் அபாயம் உள்ள தீவிர நிலை. "
                "லேசர், anti-VEGF அல்லது அறுவை சிகிச்சை மதிப்பீடு உடனடியாக தேவை."
            ),
            "precautions": [
                "24–72 மணி நேரத்திற்குள் விழித்திரை சிறப்பு மருத்துவரை உடனடியாக அணுகவும்.",
                "பரிசோதனை முடியும் வரை அதிக எடை தூக்குதல் மற்றும் கடும் உழைப்பைத் தவிர்க்கவும்.",
                "திடீர் பார்வை இழப்பு அல்லது இரத்த மங்கல் ஏற்பட்டால் உடனே அவசர பிரிவிற்கு செல்லவும்.",
            ],
            "referral_window": "அவசர VTDR — 24–72 மணி நேரத்திற்குள் விழித்திரை நிபுணர்",
        },
    },
}


def get_protocol(grade: int) -> GradeProtocol:
    clamped = max(0, min(4, int(grade)))
    return SEVERITY_PROTOCOLS[clamped]
