"""Rule-based de-identification and clinical extraction.

detect_pii finds the eight PII entity types and returns character spans;
render_deidentified masks them; extract_clinical_data normalises diagnoses,
medications, vitals and labs to the canonical vocabulary and units in
DATA_DICTIONARY.md (including unit conversions and negation handling).
"""
from __future__ import annotations

import re
from typing import Any

DATE_PATTERN = re.compile(
    r"\b(?:\d{2}[./-]\d{2}[./-](?:\d{2}|\d{4})|\d{2}-[A-Za-z]{3}-\d{4}|\d{4}-\d{2}-\d{2})\b"
)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?:\+\d{1,3}[ -]?)?(?:\(?\d{2,5}\)?[ /-]?){2,4}\d{3,8}")
ID_PATTERN = re.compile(r"\b(?:B-\d{6}|CHN-\d{7}|HYD\d{6}|BER/\d{4}/\d{2}|UHID/\d{5}/\d{2}|MRN-\d{2}-\d{5})\b")

# A person name: one to three capitalised tokens (German umlauts and ss included).
# The token class is deliberately case-sensitive (starts uppercase) so it cannot
# swallow following lowercase words; anchor words use scoped (?i:...) instead.
_NAME = r"[A-ZÄÖÜ][a-zäöüß'’\-]+(?:[ ]+[A-ZÄÖÜ][a-zäöüß'’\-]+){1,2}"

# Patient name: tried in priority order; the first anchor that fires wins
# (exactly one patient name per note). Covers "Patient:/Name:/Pt " prefixes and
# the prefix-free layouts "<Name>, born ...", "<Name> / <ID> / ...", "<Name> (DOB ...".
PATIENT_NAME_ANCHORS = [
    re.compile(r"(?i:\bpatient\b|\bpt\b)\s*:?\s+(" + _NAME + r")"),
    re.compile(r"(?i:\bname\b)\s*:?\s+(" + _NAME + r")"),
    re.compile(r"(" + _NAME + r")(?=\s*,\s*(?i:born)\b)"),
    re.compile(r"(" + _NAME + r")(?=\s*/\s*[A-Z0-9])"),
    re.compile(r"(" + _NAME + r")(?=\s*\(\s*(?i:dob|born))"),
]

# Clinician name: label-style anchors across the three nodes. The optional "Dr"
# title sits outside the capture group so the span excludes it. Repeated mentions
# (header plus signature) are found afterwards by searching each captured name.
CLINICIAN_PATTERN = re.compile(
    r"(?i:attending physician|treating clinician|consultant|responsible doctor|"
    r"reviewed by|electronically signed by|signed by|signed|author|"
    r"physician|clinician)\s*:?\s+(?:[Dd][Rr]\.?\s+)?(" + _NAME + r")"
)

# Address: matched by shape so the anchor word (Address:/Residence/Home/from) can
# vary. Indian form ends "<City> <6-digit PIN>"; Berlin form ends "<5-digit> Berlin".
ADDRESS_PATTERNS = [
    re.compile(r"Flat\s+[0-9]+-[A-Za-z],\s*[0-9]+\s+[A-Za-z0-9 .'\-]+?,\s*(?:Chennai|Hyderabad)\s+[0-9]{6}"),
    re.compile(r"[A-ZÄÖÜ][A-Za-zäöüß.\-]+\s+[0-9]+,\s*[0-9]{5}\s+Berlin"),
]

# Canonical diagnosis -> lowercase phrase synonyms (substring match).
DIAGNOSIS_TERMS = {
    "atrial_fibrillation": ("atrial fibrillation", "vorhofflimmern"),
    "heart_failure": ("heart failure", "cardiac failure", "lv failure", "left ventricular failure", "ventricular failure"),
    "hypertension": ("hypertension", "hypertensive"),
    "type_2_diabetes": ("type 2 diabetes", "type 2 dm", "type ii diabetes", "diabetes mellitus", "diabetes"),
    "chronic_kidney_disease": ("chronic kidney disease", "chronic renal disease", "chronic renal dysfunction", "chronic renal failure", "chronic renal impairment"),
    "coronary_artery_disease": ("coronary artery disease", "coronary disease", "ischemic heart disease", "ischaemic heart disease"),
    "acute_coronary_syndrome": ("acute coronary syndrome", "unstable angina"),
    "pneumonia": ("pneumonia", "infective consolidation"),
    "copd": ("chronic obstructive pulmonary disease",),
}
# Canonical diagnosis -> uppercase abbreviations (word-boundary, case-sensitive so
# we do not match lowercase substrings inside ordinary words).
DIAGNOSIS_ABBREV = {
    "atrial_fibrillation": ("AF", "AFib"),
    "heart_failure": ("HFrEF", "HFpEF", "CHF"),
    "hypertension": ("HTN",),
    "type_2_diabetes": ("T2DM", "T2D", "DM2"),
    "chronic_kidney_disease": ("CKD",),
    "coronary_artery_disease": ("CAD", "IHD"),
    "acute_coronary_syndrome": ("ACS", "NSTEMI", "STEMI"),
    "pneumonia": ("CAP",),
    "copd": ("COPD",),
}
# Canonical medication -> lowercase synonyms/brands (substring match).
MED_TERMS = {
    "apixaban": ("apixaban", "eliquis"),
    "rivaroxaban": ("rivaroxaban", "xarelto"),
    "warfarin": ("warfarin", "coumadin", "marevan"),
    "metoprolol": ("metoprolol",),
    "bisoprolol": ("bisoprolol",),
    "furosemide": ("furosemide", "frusemide", "lasix"),
    "ramipril": ("ramipril",),
    "amlodipine": ("amlodipine",),
    "metformin": ("metformin",),
    "insulin": ("insulin",),
    "atorvastatin": ("atorvastatin",),
    "aspirin": ("aspirin", "acetylsalicylic"),
    "clopidogrel": ("clopidogrel",),
    "amiodarone": ("amiodarone",),
    "digoxin": ("digoxin",),
    "azithromycin": ("azithromycin", "azithro"),
}
MED_ABBREV = {"aspirin": ("ASA",)}

# Negation / non-active cues: a diagnosis mention preceded (within its clause) by
# one of these is not an active diagnosis and is dropped.
NEG_CUES = (
    "no evidence of", "no known", "without", "denies", "denied", "negative for",
    "free of", "ruled out", "r/o ", "family history", "fh of", "suspected",
    "query ", "possible ", "no ",
)


def _clause_before(note: str, start: int, width: int = 45) -> str:
    """Lowercased text from the nearest clause separator up to `start`."""
    seg = note[max(0, start - width) : start]
    for sep in ";[]\n.":
        idx = seg.rfind(sep)
        if idx != -1:
            seg = seg[idx + 1 :]
    return seg.lower()


def _is_negated(note: str, start: int) -> bool:
    return any(cue in _clause_before(note, start) for cue in NEG_CUES)


def _match_diagnoses(note: str) -> list[str]:
    low = note.lower()
    found: set[str] = set()
    for canonical, phrases in DIAGNOSIS_TERMS.items():
        for phrase in phrases:
            if any(not _is_negated(note, m.start()) for m in re.finditer(re.escape(phrase), low)):
                found.add(canonical)
                break
    for canonical, abbrevs in DIAGNOSIS_ABBREV.items():
        if canonical in found:
            continue
        for abbrev in abbrevs:
            if any(not _is_negated(note, m.start()) for m in re.finditer(r"\b" + re.escape(abbrev) + r"\b", note)):
                found.add(canonical)
                break
    return sorted(found)


def _match_medications(note: str) -> list[str]:
    low = note.lower()
    found = {canonical for canonical, terms in MED_TERMS.items() if any(t in low for t in terms)}
    for canonical, abbrevs in MED_ABBREV.items():
        if canonical not in found and any(re.search(r"\b" + re.escape(a) + r"\b", note) for a in abbrevs):
            found.add(canonical)
    return sorted(found)


def _creatinine(note: str) -> float | None:
    match = re.search(
        r"creatinine\s*[=:]?\s*(\d+(?:[.,]\d+)?)\s*(mg/dl|µmol/l|μmol/l|umol/l)",
        note, flags=re.IGNORECASE,
    )
    if not match:
        return None
    value = float(match.group(1).replace(",", "."))
    if match.group(2).lower() != "mg/dl":        # convert micromol/L -> mg/dL
        value = round(value / 88.4, 2)
    return value


def _hemoglobin(note: str) -> float | None:
    match = re.search(
        r"(?:hemoglobin|haemoglobin|\bhb\b)\s*[=:]?\s*(\d+(?:[.,]\d+)?)\s*(g/dl|g/l)",
        note, flags=re.IGNORECASE,
    )
    if not match:
        return None
    value = float(match.group(1).replace(",", "."))
    if match.group(2).lower() == "g/l":           # convert g/L -> g/dL
        value = round(value / 10.0, 1)
    return value


def _add_span(spans: list[dict[str, Any]], start: int, end: int, label: str) -> None:
    if start < 0 or end <= start:
        return
    for span in spans:
        if start < span["end"] and end > span["start"]:
            return
    spans.append({"start": start, "end": end, "label": label})


def detect_pii(note: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for match in EMAIL_PATTERN.finditer(note):
        _add_span(spans, *match.span(), "EMAIL")
    for match in ID_PATTERN.finditer(note):
        _add_span(spans, *match.span(), "PATIENT_ID")

    # Dates: label by nearby context word (DOB/born -> birth, else encounter).
    for match in DATE_PATTERN.finditer(note):
        context = note[max(0, match.start() - 20) : match.start()].lower()
        label = "DATE_OF_BIRTH" if "dob" in context or "born" in context else "ENCOUNTER_DATE"
        _add_span(spans, *match.span(), label)

    for match in PHONE_PATTERN.finditer(note):
        candidate = match.group(0)
        context = note[max(0, match.start() - 15) : match.start()].lower()
        if any(token in context for token in ("phone", "telephone", "mobile", "contact", "ph ")) and sum(ch.isdigit() for ch in candidate) >= 8:
            _add_span(spans, *match.span(), "PHONE_NUMBER")

    # Address (shape-based, added before names so house numbers are not mislabelled).
    for pattern in ADDRESS_PATTERNS:
        for match in pattern.finditer(note):
            _add_span(spans, *match.span(), "ADDRESS")

    # Patient name: first matching anchor wins.
    for pattern in PATIENT_NAME_ANCHORS:
        match = pattern.search(note)
        if match:
            _add_span(spans, match.start(1), match.end(1), "PATIENT_NAME")
            break

    # Clinician name: anchored mentions, then every repeat of each captured name.
    clinician_names: list[str] = []
    for match in CLINICIAN_PATTERN.finditer(note):
        _add_span(spans, match.start(1), match.end(1), "CLINICIAN_NAME")
        clinician_names.append(match.group(1))
    for name in dict.fromkeys(clinician_names):
        for match in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", note):
            _add_span(spans, match.start(), match.end(), "CLINICIAN_NAME")

    return sorted(spans, key=lambda item: (item["start"], item["end"]))


def render_deidentified(note: str, spans: list[dict[str, Any]]) -> str:
    output = note
    for span in reversed(spans):
        output = output[: span["start"]] + f"[{span['label']}]" + output[span["end"] :]
    return output


def _first_number(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", "."))
    except ValueError:
        return None


def extract_clinical_data(note: str) -> dict[str, Any]:
    lower = note.lower()
    diagnoses = _match_diagnoses(note)
    medications = _match_medications(note)

    heart_rate = _first_number(r"(?:\bhr\b|pulse|ventricular rate)\s*[=:]?\s*(\d{2,3})", note)
    systolic_bp = _first_number(r"(?:\bbp\b|blood pressure)\s*[=:]?\s*(\d{2,3})(?:\s*/|\s+over\s+)", note)
    creatinine = _creatinine(note)
    hemoglobin = _hemoglobin(note)
    lvef = _first_number(r"(?:lvef|\bef\b|ejection fraction(?: approximately)?)\s*(?:of\s*)?[=:]?\s*(\d{1,3})", note)

    if any(token in lower for token in ("never smoked", "non-smoker", "no tobacco use")):
        smoking = "never"
    elif any(token in lower for token in ("former smoker", "ex-smoker", "stopped smoking")):
        smoking = "former"
    elif any(token in lower for token in ("current smoker", "actively smokes", "ongoing tobacco")):
        smoking = "current"
    else:
        smoking = None

    if any(token in lower for token in ("nkda", "no known drug allergies", "no medication allergy")):
        allergy = "none"
    elif "penicillin" in lower:
        allergy = "penicillin"
    elif any(token in lower for token in ("nsaid", "ibuprofen", "non-steroidal")):
        allergy = "nsaid"
    elif "contrast" in lower:
        allergy = "iodinated_contrast"
    else:
        allergy = None

    return {
        "diagnoses": sorted(diagnoses),
        "medications": sorted(medications),
        "heart_rate_bpm": int(heart_rate) if heart_rate is not None else None,
        "systolic_bp_mmhg": int(systolic_bp) if systolic_bp is not None else None,
        "creatinine_mg_dl": creatinine,
        "hemoglobin_g_dl": hemoglobin,
        "lvef_percent": int(lvef) if lvef is not None else None,
        "smoking_status": smoking,
        "allergy": allergy,
    }
