"""Tests for the de-identification, extraction and federated model."""
import numpy as np

from src.baseline import detect_pii, extract_clinical_data
from src import model as M


# --------------------------------------------------------------------------- #
# De-identification                                                            #
# --------------------------------------------------------------------------- #
def _texts(note, spans, label):
    return [note[s["start"]:s["end"]] for s in spans if s["label"] == label]


def test_detects_name_address_and_repeated_clinician():
    note = (
        "SYNTHETIC BERLIN CLINICAL SUMMARY\n"
        "Patient: Anton Neumann | DOB: 20.07.1948 | Case ID: B-405603\n"
        "Address: Lindenallee 170, 10117 Berlin | Telephone: +49 30 0000 3573\n"
        "Encounter date: 10.01.2025 | Attending physician: Dr. Maximilian Vogt\n"
        "Electronically signed by Dr. Maximilian Vogt; "
        "contact maximilian.vogt@synthetic-clinic.example."
    )
    spans = detect_pii(note)
    assert _texts(note, spans, "PATIENT_NAME") == ["Anton Neumann"]
    assert _texts(note, spans, "ADDRESS") == ["Lindenallee 170, 10117 Berlin"]
    # the clinician appears in the header and the signature; both are labelled
    assert _texts(note, spans, "CLINICIAN_NAME") == ["Maximilian Vogt", "Maximilian Vogt"]


def test_name_does_not_run_across_a_newline():
    note = "Treating clinician: Vivek Gupta\nDx: CAP."
    spans = detect_pii(note)
    assert _texts(note, spans, "CLINICIAN_NAME") == ["Vivek Gupta"]


def test_spans_never_overlap():
    note = ("Patient: Anton Neumann | DOB: 20.07.1948 | Case ID: B-405603 "
            "Address: Lindenallee 170, 10117 Berlin")
    spans = sorted(detect_pii(note), key=lambda s: s["start"])
    for a, b in zip(spans, spans[1:]):
        assert a["end"] <= b["start"]


def test_indian_address_shape():
    note = "from Flat 15-B, 31 Marina Cross Street, Chennai 600018; ph +91 00000 34235."
    spans = detect_pii(note)
    assert _texts(note, spans, "ADDRESS") == ["Flat 15-B, 31 Marina Cross Street, Chennai 600018"]


# --------------------------------------------------------------------------- #
# Structured extraction                                                        #
# --------------------------------------------------------------------------- #
def test_diagnosis_synonyms_and_abbreviations():
    diagnoses = extract_clinical_data("Dx: CKD; HFrEF; T2DM; HTN; CAP; rapid AF.")["diagnoses"]
    assert set(diagnoses) >= {
        "chronic_kidney_disease", "heart_failure", "type_2_diabetes",
        "hypertension", "pneumonia", "atrial_fibrillation",
    }


def test_negated_diagnosis_is_dropped():
    diagnoses = extract_clinical_data("No evidence of pneumonia. Hypertension.")["diagnoses"]
    assert "pneumonia" not in diagnoses
    assert "hypertension" in diagnoses


def test_unit_conversions_and_decimal_comma():
    assert extract_clinical_data("Hb 151 g/L")["hemoglobin_g_dl"] == 15.1
    assert extract_clinical_data("serum creatinine 109 µmol/L")["creatinine_mg_dl"] == 1.23
    assert extract_clinical_data("creatinine 1,14 mg/dL")["creatinine_mg_dl"] == 1.14


def test_medication_brand_and_short_forms():
    meds = extract_clinical_data("Rx: Eliquis 5 mg; Lasix 40 mg; ASA 75 mg; azithro 500.")["medications"]
    assert set(meds) == {"apixaban", "furosemide", "aspirin", "azithromycin"}


# --------------------------------------------------------------------------- #
# Model: features, logistic regression, FedAvg, differential privacy           #
# --------------------------------------------------------------------------- #
def test_feature_schema_and_values():
    record = {"note_text": "Dx: heart failure. HR 80 bpm.",
              "structured_features": {"age_years": 70, "sex": "male",
                                       "prior_admissions_12m": 1, "length_of_stay_days": 4,
                                       "emergency_admission": True}}
    feats = M.featurize(record)
    assert set(feats) == set(M.FEATURE_NAMES)
    assert feats["sex_male"] == 1.0
    assert feats["has_heart_failure"] == 1.0


def test_logreg_probabilities_bounded_and_learn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] > 0).astype(float)
    model = M.train_centralized(X, y, epochs=300, lr=0.5, l2=1e-3)
    p = model.predict_proba(X)
    assert p.min() >= 0.0 and p.max() <= 1.0
    assert ((p > 0.5).astype(float) == y).mean() > 0.85


def test_fedavg_agrees_with_pooled_and_converges():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4))
    w = np.array([2.0, -1.0, 0.5, 0.0])
    y = (1.0 / (1.0 + np.exp(-(X @ w))) > 0.5).astype(float)
    sites = {"a": (X[:30], y[:30]), "b": (X[30:], y[30:])}
    fed, history = M.train_federated(sites, 4, rounds=60, local_epochs=5, lr=0.3, l2=1e-3, seed=0)
    centralized = M.train_centralized(X, y, epochs=300, lr=0.3, l2=1e-3)
    assert np.allclose(fed.w, centralized.w, atol=0.05)     # converges to the pooled optimum
    assert history[-1] < history[0]                          # update norm shrinks -> converges


def test_dp_perturbs_weights_and_accountant_is_monotone():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(float)
    sites = {"a": (X[:20], y[:20]), "b": (X[20:], y[20:])}
    no_dp, _ = M.train_federated(sites, 3, rounds=10, seed=0)
    dp, _ = M.train_federated(sites, 3, rounds=10, seed=0, dp={"clip": 1.0, "noise_multiplier": 1.0})
    assert not np.allclose(no_dp.w, dp.w)
    # more noise -> smaller (stronger) epsilon
    assert M.rdp_epsilon(10, 2.0) < M.rdp_epsilon(10, 0.5)
