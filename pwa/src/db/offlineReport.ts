import type { ClinicalReport, ReportLanguage } from './dexie';

interface ProtocolEntry {
  en: Omit<ClinicalReport, 'source' | 'language' | 'generatedAt'>;
  ta: Omit<ClinicalReport, 'source' | 'language' | 'generatedAt'>;
}

/**
 * Deterministic KG Hospital + ICDR clinical triage protocols for Grades 0–4.
 * Matches PWA_BACKEND_INTEGRATION_SPEC.md §4.3 exactly.
 */
const SEVERITY_PROTOCOLS: Record<number, ProtocolEntry> = {
  0: {
    en: {
      summary: 'No Diabetic Retinopathy detected in this retinal capture. Continue routine preventive eye care.',
      severityExplanation:
        'Grade 0 (No DR): No definite microaneurysms, hemorrhages, or exudates identified on the preprocessed retinal field.',
      precautions: [
        'Schedule a routine annual dilated retinal screening.',
        'Maintain HbA1c, blood pressure, and lipid targets with your physician.',
        'Seek earlier review if you notice sudden blurred vision, floaters, or dark spots.',
      ],
      referralWindow: 'Routine annual screening (12 months)',
    },
    ta: {
      summary: 'இந்த விழித்திரை படத்தில் நீரிழிவு விழித்திரை பாதிப்பு (DR) கண்டறியப்படவில்லை. வழக்கமான வருடாந்திர பரிசோதனையை தொடரவும்.',
      severityExplanation:
        'நிலை 0 (No DR): இரத்தக் கசிவு, நுண்ணிய நாள வீக்கம் அல்லது கசிவுப் புள்ளிகள் கண்டறியப்படவில்லை.',
      precautions: [
        'வருடத்திற்கு ஒருமுறை வழக்கமான விழித்திரை பரிசோதனை செய்துகொள்ளவும்.',
        'இரத்த சர்க்கரை (HbA1c), இரத்த அழுத்தம் மற்றும் கொழுப்பு அளவைக் கட்டுக்குள் வைக்கவும்.',
        'திடீர் பார்வை மங்கல் அல்லது கரும்புள்ளிகள் தோன்றினால் உடனடியாக மருத்துவரை அணுகவும்.',
      ],
      referralWindow: 'வழக்கமான வருடாந்திர பரிசோதனை (12 மாதங்கள்)',
    },
  },
  1: {
    en: {
      summary: 'Mild Non-Proliferative Diabetic Retinopathy (Mild NPDR) suspected. Non-urgent metabolic optimization and follow-up recommended.',
      severityExplanation:
        'Grade 1 (Mild NPDR): Early microvascular changes may be present. Not typically an urgent referral unless macular edema symptoms occur.',
      precautions: [
        'Repeat retinal screening in 6–12 months to monitor progression.',
        'Work with your primary doctor to tighten glycemic (HbA1c), BP, and cholesterol control.',
        'Report any new visual distortion, straight lines appearing wavy, or sudden blur.',
      ],
      referralWindow: 'Repeat screening in 6–12 months (non-urgent)',
    },
    ta: {
      summary: 'லேசான நீரிழிவு விழித்திரை பாதிப்பு (Mild NPDR) இருக்கலாம். சர்க்கரை அளவைக் கட்டுப்படுத்தி 6–12 மாதங்களில் மீண்டும் பரிசோதிக்கவும்.',
      severityExplanation:
        'நிலை 1 (Mild NPDR): ஆரம்ப நிலை நுண்ணிய இரத்த நாள மாற்றங்கள் இருக்கலாம். பொதுவாக அவசரப் பரிந்துரை தேவையில்லை.',
      precautions: [
        '6 முதல் 12 மாதங்களில் மீண்டும் விழித்திரை பரிசோதனை செய்துகொள்ளவும்.',
        'இரத்த சர்க்கரை (HbA1c), இரத்த அழுத்தம் மற்றும் கொழுப்பைக் கட்டுக்குள் வைக்கவும்.',
        'பார்வையில் நெளிவு அல்லது மங்கல் ஏற்பட்டால் உடனே கண் மருத்துவரைச் சந்திக்கவும்.',
      ],
      referralWindow: '6–12 மாதங்களில் மறு பரிசோதனை (அவசரமற்றது)',
    },
  },
  2: {
    en: {
      summary: 'Moderate NPDR flagged — REFERABLE DR. Schedule an ophthalmologist evaluation within 4–6 weeks.',
      severityExplanation:
        'Grade 2 (Moderate NPDR): Progression beyond mild microaneurysms detected. KG Hospital protocol requires specialist assessment and OCT screening to rule out macular edema.',
      precautions: [
        'Book an ophthalmologist appointment within 4–6 weeks for dilated exam and OCT.',
        'Strictly adhere to prescribed diabetes and blood pressure medications.',
        'Avoid delaying evaluation even if vision currently feels normal (early DR is often asymptomatic).',
      ],
      referralWindow: 'Referable DR — Ophthalmologist review within 4–6 weeks',
    },
    ta: {
      summary: 'மிதமான நீரிழிவு விழித்திரை பாதிப்பு (Moderate NPDR) — பரிந்துரைக்கப்படும் நிலை (Referable DR). 4–6 வாரங்களுக்குள் கண் மருத்துவரை அணுகவும்.',
      severityExplanation:
        'நிலை 2 (Moderate NPDR): நுண்ணிய மாற்றங்களுக்கு மேல் பாதிப்பு உள்ளதால் நிபுணர் பரிசோதனை மற்றும் OCT ஸ்கேன் அவசியம்.',
      precautions: [
        '4–6 வாரங்களுக்குள் கண் மருத்துவரைச் சந்தித்து OCT பரிசோதனை செய்யவும்.',
        'சர்க்கரை மற்றும் இரத்த அழுத்த மருந்துகளை தவறாமல் எடுத்துக்கொள்ளவும்.',
        'தற்போது பார்வை தெளிவாக இருந்தாலும் பரிசோதனையை தள்ளிப்போட வேண்டாம்.',
      ],
      referralWindow: 'பரிந்துரைக்கப்படும் DR — 4–6 வாரங்களுக்குள் கண் மருத்துவர் பரிசோதனை',
    },
  },
  3: {
    en: {
      summary: 'Severe NPDR flagged — URGENT REFERABLE DR (VTDR). Refer to an ophthalmologist within 1–2 weeks.',
      severityExplanation:
        'Grade 3 (Severe NPDR): High risk of progression to proliferative, vision-threatening retinopathy. Specialist review is required for potential pan-retinal laser photocoagulation and OCT.',
      precautions: [
        'Arrange urgent ophthalmologist referral within 1–2 weeks.',
        'Carry this screening summary and recent HbA1c/blood pressure readings to the specialist.',
        'Go to eye emergency care immediately if sudden vision loss, dark curtain, or flashes appear.',
      ],
      referralWindow: 'Urgent VTDR — Ophthalmologist referral within 1–2 weeks',
    },
    ta: {
      summary: 'தீவிரமான நீரிழிவு விழித்திரை பாதிப்பு (Severe NPDR) — அவசரப் பரிந்துரை (VTDR). 1–2 வாரங்களுக்குள் கண் மருத்துவரை அணுகவும்.',
      severityExplanation:
        'நிலை 3 (Severe NPDR): பார்வையை பாதிக்கும் அடுத்த நிலைக்கு செல்லும் அபாயம் அதிகம். லேசர் மற்றும் OCT சிகிச்சைக்கான நிபுணர் மதிப்பீடு அவசியம்.',
      precautions: [
        '1–2 வாரங்களுக்குள் அவசரமாக கண் மருத்துவரைச் சந்திக்கவும்.',
        'இந்த அறிக்கை மற்றும் சமீபத்திய HbA1c, இரத்த அழுத்த பதிவுகளை எடுத்துச் செல்லவும்.',
        'திடீர் பார்வை குறைபாடு அல்லது கரும் திரை போன்ற அறிகுறிகள் இருந்தால் உடனே அவசர சிகிச்சை பெறவும்.',
      ],
      referralWindow: 'அவசர VTDR — 1–2 வாரங்களுக்குள் கண் மருத்துவர் பரிந்துரை',
    },
  },
  4: {
    en: {
      summary: 'Proliferative Diabetic Retinopathy (PDR) flagged — IMMEDIATE EMERGENCY REFERRAL (VTDR). Seek vitreoretinal care within 24–72 hours.',
      severityExplanation:
        'Grade 4 (Proliferative DR): Vision-threatening stage with elevated risk of vitreous hemorrhage or retinal detachment. Requires urgent laser, anti-VEGF, or vitrectomy evaluation.',
      precautions: [
        'Refer immediately to a vitreoretinal specialist within 24–72 hours.',
        'Avoid strenuous heavy lifting, straining, or sudden head jerks until evaluated.',
        'Present directly to an eye emergency unit for sudden floaters, haze, or vision loss.',
      ],
      referralWindow: 'Emergency VTDR — Vitreoretinal specialist within 24–72 hours',
    },
    ta: {
      summary: 'முற்றிய நீரிழிவு விழித்திரை பாதிப்பு (PDR) — உடனடி அவசரப் பரிந்துரை (VTDR). 24–72 மணி நேரத்திற்குள் விழித்திரை நிபுணரை அணுகவும்.',
      severityExplanation:
        'நிலை 4 (PDR): விழித்திரை இரத்தக் கசிவு அல்லது விழித்திரை விலகல் அபாயம் உள்ள தீவிர நிலை. லேசர் அல்லது anti-VEGF சிகிச்சைக்கான உடனடி மதிப்பீடு தேவை.',
      precautions: [
        '24–72 மணி நேரத்திற்குள் விழித்திரை சிறப்பு மருத்துவரை உடனடியாக அணுகவும்.',
        'மருத்துவப் பரிசோதனை முடியும் வரை அதிக எடை தூக்குதல் மற்றும் கடும் உழைப்பைத் தவிர்க்கவும்.',
        'திடீர் பார்வை இழப்பு அல்லது இரத்த மங்கல் ஏற்பட்டால் உடனே அவசர கண் பிரிவிற்கு செல்லவும்.',
      ],
      referralWindow: 'அவசர VTDR — 24–72 மணி நேரத்திற்குள் விழித்திரை நிபுணர்',
    },
  },
};

export function generateOfflineReport(
  grade: number,
  language: ReportLanguage = 'en',
  isReferableOverride = false,
): ClinicalReport {
  const clamped = Math.min(4, Math.max(0, Math.round(grade)));
  const entry = SEVERITY_PROTOCOLS[clamped][language];

  let summary = entry.summary;
  let referralWindow = entry.referralWindow;

  // Sensitivity-first safeguard: if predicted Grade 0/1 but referable score meets the model cutoff
  if (isReferableOverride && clamped < 2) {
    if (language === 'ta') {
      summary = `${entry.summary} இருப்பினும் மொத்த பரிந்துரை நிகழ்தகவு பரிந்துரை வரம்பை எட்டியதால் பாதுகாப்பிற்காக 4–6 வாரங்களுக்குள் கண் மருத்துவர் பரிசோதனை பரிந்துரைக்கப்படுகிறது.`;
      referralWindow = 'எச்சரிக்கை பரிந்துரை — 4–6 வாரங்களுக்குள் கண் மருத்துவர் மதிப்பீடு';
    } else {
      summary = `${entry.summary} However, combined referable DR probability meets the referral threshold; a precautionary ophthalmologist review is recommended within 4–6 weeks.`;
      referralWindow = 'Precautionary Referable Flag — Ophthalmologist review within 4–6 weeks';
    }
  }

  return {
    summary,
    severityExplanation: entry.severityExplanation,
    precautions: [...entry.precautions],
    referralWindow,
    source: 'offline_template',
    language,
    generatedAt: new Date().toISOString(),
  };
}

export const GRADE_META: Record<
  number,
  { label: string; shortLabel: string; badgeClass: string; borderClass: string; barClass: string }
> = {
  0: {
    label: 'No DR',
    shortLabel: 'Grade 0',
    badgeClass: 'bg-emerald-100 text-emerald-800 border-emerald-200',
    borderClass: 'border-emerald-300',
    barClass: 'bg-emerald-500',
  },
  1: {
    label: 'Mild NPDR',
    shortLabel: 'Grade 1',
    badgeClass: 'bg-sky-100 text-sky-800 border-sky-200',
    borderClass: 'border-sky-300',
    barClass: 'bg-sky-500',
  },
  2: {
    label: 'Moderate NPDR',
    shortLabel: 'Grade 2',
    badgeClass: 'bg-amber-100 text-amber-900 border-amber-300',
    borderClass: 'border-amber-400',
    barClass: 'bg-amber-500',
  },
  3: {
    label: 'Severe NPDR',
    shortLabel: 'Grade 3',
    badgeClass: 'bg-orange-100 text-orange-900 border-orange-300',
    borderClass: 'border-orange-400',
    barClass: 'bg-orange-500',
  },
  4: {
    label: 'Proliferative DR',
    shortLabel: 'Grade 4',
    badgeClass: 'bg-red-100 text-red-900 border-red-300',
    borderClass: 'border-red-500',
    barClass: 'bg-red-600',
  },
};
