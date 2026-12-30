"""Groq LLM RAG clinical report generator with deterministic template fallback."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from app.config import get_settings
from app.knowledge_base import CLINICAL_DISCLAIMER, get_protocol

logger = logging.getLogger(__name__)


def build_template_fallback(
    grade: int,
    language: str = "en",
    referable_override: bool = False,
) -> Dict[str, Any]:
    lang = "ta" if language == "ta" else "en"
    protocol = get_protocol(grade)
    localized = protocol[lang]

    summary = localized["summary"]
    referral_window = localized["referral_window"]

    if referable_override and grade < 2:
        if lang == "ta":
            summary = (
                f"{summary} இருப்பினும் மொத்த பரிந்துரை நிகழ்தகவு பரிந்துரை வரம்பை எட்டியதால் "
                "பாதுகாப்பிற்காக 4–6 வாரங்களுக்குள் கண் மருத்துவர் மதிப்பீடு பரிந்துரைக்கப்படுகிறது."
            )
            referral_window = "எச்சரிக்கை பரிந்துரை — 4–6 வாரங்களுக்குள் கண் மருத்துவர் மதிப்பீடு"
        else:
            summary = (
                f"{summary} However, combined referable DR probability meets the referral threshold; "
                "a precautionary ophthalmologist review is recommended within 4–6 weeks."
            )
            referral_window = "Precautionary Referable Flag — Ophthalmologist review within 4–6 weeks"

    return {
        "summary": summary,
        "severity_explanation": localized["severity_explanation"],
        "precautions": list(localized["precautions"]),
        "referral_window": referral_window,
        "source": "template_fallback",
    }


def _validate_rag_json(raw: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    summary = raw.get("summary")
    explanation = raw.get("severity_explanation")
    precautions = raw.get("precautions")
    referral_window = raw.get("referral_window")

    if (
        not isinstance(summary, str)
        or not summary.strip()
        or not isinstance(explanation, str)
        or not explanation.strip()
        or not isinstance(referral_window, str)
        or not referral_window.strip()
        or not isinstance(precautions, list)
        or not all(isinstance(p, str) and p.strip() for p in precautions)
        or len(precautions) == 0
    ):
        raise ValueError("LLM returned incomplete JSON schema.")

    return {
        "summary": summary.strip(),
        "severity_explanation": explanation.strip(),
        "precautions": [p.strip() for p in precautions[:5]],
        "referral_window": referral_window.strip(),
        "source": "groq_rag",
    }


def generate_clinical_report(
    *,
    patient_code: str,
    age: int,
    diabetes_years: float,
    hba1c: float | None,
    eye: str,
    grade: int,
    confidence: float,
    referable: bool,
    low_quality_override: bool = False,
    language: str = "en",
) -> Dict[str, Any]:
    """Generates a grounded clinical triage report via Groq, falling back deterministically."""
    lang = "ta" if language == "ta" else "en"
    fallback = build_template_fallback(
        grade=grade,
        language=lang,
        referable_override=referable and grade < 2,
    )

    settings = get_settings()
    if not settings.groq_configured:
        return fallback

    referable_override = bool(referable and grade < 2)
    protocol = get_protocol(grade)
    grounded_en = build_template_fallback(
        grade=grade,
        language="en",
        referable_override=referable_override,
    )
    language_instruction = (
        "Respond strictly in clear, patient-friendly Tamil (தமிழ்) while keeping medical acronyms (DR, NPDR, PDR, OCT, HbA1c) readable."
        if lang == "ta"
        else "Respond strictly in clear, concise clinical English."
    )

    system_prompt = (
        "You are DRScreen, a clinical diabetic retinopathy triage assistant. "
        "You MUST stay strictly grounded in the provided ICDR clinical ophthalmology referral protocol. "
        "Do NOT invent medications, dosages, or diagnoses. "
        f"Always respect this safety framing: {CLINICAL_DISCLAIMER} "
        "Return ONLY valid JSON with keys: "
        '"summary" (string), "severity_explanation" (string), '
        '"precautions" (array of 3 concise strings), "referral_window" (string).'
    )

    user_prompt = json.dumps(
        {
            "instruction": language_instruction,
            "patient_context": {
                "patient_code": patient_code,
                "age": age,
                "diabetes_years": diabetes_years,
                "hba1c": hba1c,
                "eye": eye,
                "predicted_grade": grade,
                "class_name": protocol["class_name"],
                "confidence_pct": round(confidence * 100, 1),
                "referable_dr": bool(referable or grade >= 2),
                "low_quality_override": low_quality_override,
            },
            "grounded_protocol": {
                "urgency": "referable" if referable_override else protocol["urgency"],
                "baseline_summary": grounded_en["summary"],
                "baseline_explanation": grounded_en["severity_explanation"],
                "baseline_precautions": grounded_en["precautions"],
                "required_referral_window": grounded_en["referral_window"],
            },
        },
        ensure_ascii=False,
    )

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            timeout=15.0,
        )
        completion = client.chat.completions.create(
            model=settings.groq_model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = completion.choices[0].message.content or ""
        parsed = json.loads(content)
        return _validate_rag_json(parsed, fallback)
    except Exception as exc:
        logger.warning("Groq RAG generation failed (%s); using deterministic fallback.", exc)
        return fallback
