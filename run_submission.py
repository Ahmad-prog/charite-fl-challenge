#!/usr/bin/env python3
"""Challenge entry point.

De-identification and clinical extraction are rule-based (src.baseline). The
30-day readmission prediction is produced by a FedAvg federated logistic
regression (src.model). For transparency the script also trains per-node local
models, a centralized reference, and a DP-FedAvg variant, and records their
cross-validated metrics plus the privacy accounting in the artifacts directory.
The emitted `readmission_probability` is the (non-DP) federated model, since that
is the privacy-respecting deliverable the scenario asks for.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.baseline import detect_pii, extract_clinical_data, render_deidentified
from src import model as M

SEED = 7
FED_CFG = dict(rounds=40, local_epochs=10, lr=0.3, l2=1e-2, seed=SEED)
DP_CFG = {"clip": 1.0, "noise_multiplier": 1.0}
DP_DELTA = 1e-5


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"n": int(len(y)), "prevalence": round(float(np.mean(y)), 3)}
    try:
        out["roc_auc"] = round(float(roc_auc_score(y, p)), 4)
    except ValueError:
        out["roc_auc"] = None
    try:
        out["average_precision"] = round(float(average_precision_score(y, p)), 4)
    except ValueError:
        out["average_precision"] = None
    out["brier"] = round(float(brier_score_loss(y, p)), 4)
    return out


def _metrics(y: np.ndarray, p: np.ndarray, site: list[str]) -> dict[str, Any]:
    site = np.array(site)
    by = {s: _scores(y[site == s], p[site == s]) for s in sorted(set(site))}
    return {"overall": _scores(y, p), "by_site": by,
            "worst_site_roc_auc": min((v["roc_auc"] for v in by.values() if v["roc_auc"] is not None),
                                       default=None)}


def _stratified_folds(y: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % k].append(j)
    return [np.array(sorted(f)) for f in folds]


def _group_sites(X: np.ndarray, y: np.ndarray, site: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    site = np.array(site)
    return {s: (X[site == s], y[site == s]) for s in sorted(set(site))}


def cross_validate(feats: list[dict], y: np.ndarray, site: list[str], k: int = 5) -> dict[str, Any]:
    """Out-of-fold predictions for each training scheme, then per-site metrics."""
    n = len(y)
    oof = {m: np.full(n, np.nan) for m in ("local", "federated", "centralized", "federated_dp")}
    for val_idx in _stratified_folds(y, k, SEED):
        tr_idx = np.array([i for i in range(n) if i not in set(val_idx.tolist())])
        std = M.Standardizer().fit([feats[i] for i in tr_idx])
        Xtr, ytr = std.transform([feats[i] for i in tr_idx]), y[tr_idx]
        Xva = std.transform([feats[i] for i in val_idx])
        site_tr = [site[i] for i in tr_idx]
        sites = _group_sites(Xtr, ytr, site_tr)
        dim = Xtr.shape[1]

        cen = M.train_centralized(Xtr, ytr)
        fed, _ = M.train_federated(sites, dim, **FED_CFG)
        feddp, _ = M.train_federated(sites, dim, dp=DP_CFG, **FED_CFG)
        locals_ = M.train_local(sites)
        oof["centralized"][val_idx] = cen.predict_proba(Xva)
        oof["federated"][val_idx] = fed.predict_proba(Xva)
        oof["federated_dp"][val_idx] = feddp.predict_proba(Xva)
        for pos, i in enumerate(val_idx):
            m = locals_.get(site[i], cen)
            oof["local"][i] = m.predict_proba(Xva[pos:pos + 1])[0]
    return {name: _metrics(y, preds, site) for name, preds in oof.items()}, oof


def bootstrap_auc(y: np.ndarray, oof: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 7) -> dict:
    """Paired bootstrap 95% CIs for each model's ROC-AUC and the federated-minus-local gap."""
    rng = np.random.default_rng(seed)
    n = len(y)
    cols: dict[str, list[float]] = {k: [] for k in oof}
    gap: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.min() == ys.max():            # skip degenerate single-class resamples
            continue
        aucs = {k: roc_auc_score(ys, v[idx]) for k, v in oof.items()}
        for k, a in aucs.items():
            cols[k].append(a)
        gap.append(aucs["federated"] - aucs["local"])

    def ci(values: list[float]) -> dict:
        arr = np.array(values)
        return {"mean": round(float(arr.mean()), 4),
                "ci95": [round(float(np.percentile(arr, 2.5)), 4),
                          round(float(np.percentile(arr, 97.5)), 4)]}

    out = {k: ci(v) for k, v in cols.items()}
    out["federated_minus_local"] = ci(gap)
    out["n_bootstrap"] = len(gap)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    args = parser.parse_args()

    train_records = read_jsonl(args.train)
    eval_records = read_jsonl(args.input)

    feats_train = [M.featurize(r) for r in train_records]
    y_train = np.array([int(r["labels"]["readmission_30d"]) for r in train_records])
    site_train = [r["hospital_id"] for r in train_records]

    cv, oof = cross_validate(feats_train, y_train, site_train)

    # Uncertainty on the headline comparison: a paired bootstrap over the 120
    # cross-validated predictions gives 95% CIs for each model's AUC and for the
    # federated-minus-local gap. Non-DP FedAvg is deterministic (zero init + full
    # batch GD), so there is no training-seed variance; sampling variance is what
    # matters, and this quantifies it.
    auc_ci = bootstrap_auc(y_train, oof)

    # Final models on all training data.
    std = M.Standardizer().fit(feats_train)
    X = std.transform(feats_train)
    sites = _group_sites(X, y_train, site_train)
    federated, history = M.train_federated(sites, X.shape[1], **FED_CFG)

    # Predictions: de-id + extraction (rule-based) + federated readmission probability.
    feats_eval = [M.featurize(r) for r in eval_records]
    probs = federated.predict_proba(std.transform(feats_eval))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record, prob in zip(eval_records, probs):
            spans = detect_pii(record["note_text"])
            handle.write(json.dumps({
                "case_id": record["case_id"],
                "pii_entities": spans,
                "deidentified_text": render_deidentified(record["note_text"], spans),
                "extracted_clinical_data": extract_clinical_data(record["note_text"]),
                "readmission_probability": float(np.clip(prob, 0.0, 1.0)),
            }, ensure_ascii=False) + "\n")

    # Artifacts.
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    payload_floats = X.shape[1] + 1
    experiment_summary = {
        "implementation": "fedavg_logistic_regression",
        "feature_names": M.FEATURE_NAMES,
        "served_model": "federated",
        "training_config": {**FED_CFG, "optimizer": "full_batch_gradient_descent",
                             "client_weighting": "by_node_sample_count"},
        "nodes": {s: {"n": int(len(y)), "prevalence": round(float(np.mean(y)), 3)}
                   for s, (xx, y) in sites.items()},
        "communication": {
            "exchanged": ("model weight vector per round; raw patient rows never leave a node. "
                          "The feature standardizer is fit on pooled training statistics, which a "
                          "strict deployment would obtain by secure aggregation (see limitations)."),
            "payload_floats_per_node_per_direction_per_round": payload_floats,
            "rounds": FED_CFG["rounds"],
        },
        "metrics_cross_validated_5fold": cv,
        "uncertainty_bootstrap_auc": auc_ci,
        "determinism_note": ("non-DP FedAvg is deterministic (zero init + full-batch GD), "
                             "so the reported CIs are sampling variance, not training-seed variance"),
        "convergence_update_norm_per_round": [round(h, 5) for h in history],
        "non_iid_notes": (
            "Prevalence and case mix differ by node (see nodes/prevalence); Berlin "
            "patients are older and harder to separate. The federated model matches the "
            "centralized reference overall while keeping each node's raw rows local."),
        "privacy": "see privacy_summary.json",
    }
    (args.artifacts_dir / "experiment_summary.json").write_text(
        json.dumps(experiment_summary, indent=2), encoding="utf-8")

    epsilon = M.rdp_epsilon(FED_CFG["rounds"], DP_CFG["noise_multiplier"], DP_DELTA)
    privacy_summary = {
        "mechanism": ("client-level DP-FedAvg: clip each node's whole update to L2 norm C, "
                      "sum the clipped updates, add Gaussian noise N(0, (zC)^2), divide by the "
                      "number of nodes. Under add/remove-one-node adjacency the summed update "
                      "has L2 sensitivity C, so the noise multiplier is exactly z."),
        "level": "client-level (per hospital node), NOT per-record",
        "implementation_status": "implemented (src.model.train_federated dp=...), evaluated by cross-validation",
        "protected_asset": ("the influence of any single hospital node's entire data contribution "
                            "on the released model (node-level membership)"),
        "adversary": "an honest-but-curious server or peer node observing the exchanged weight updates",
        "trust_assumptions": "nodes trust the aggregator to add the agreed noise; no secure aggregation is modelled here",
        "parameters": {"clip_C": DP_CFG["clip"], "noise_multiplier_z": DP_CFG["noise_multiplier"],
                        "rounds": FED_CFG["rounds"], "delta": DP_DELTA},
        "privacy_guarantee": {"epsilon": round(epsilon, 2), "delta": DP_DELTA,
                               "accounting": "Renyi DP of the Gaussian mechanism composed over rounds, minimised over order"},
        "utility_cost": {"federated_no_dp_overall": cv["federated"]["overall"],
                          "federated_dp_overall": cv["federated_dp"]["overall"]},
        "does_not_guarantee": (
            "FedAvg alone is NOT a formal privacy guarantee: raw updates can leak training data; "
            "only the clipping+noise mechanism provides the epsilon above. This is also NOT "
            "record-level DP: membership of an individual patient is not formally protected. "
            "Record-level protection needs per-example gradient clipping (DP-SGD) inside each node, "
            "which is left as future work."),
        "limitations": (
            "With only 3 nodes, ~120 rows and 40 rounds, epsilon is large (weak formal guarantee) "
            "and client-level DP over 3 clients is coarse; stronger privacy needs fewer rounds, "
            "more noise, more nodes/data, per-example DP-SGD, or secure aggregation. No subsampling "
            "amplification is claimed (all nodes participate each round)."),
    }
    (args.artifacts_dir / "privacy_summary.json").write_text(
        json.dumps(privacy_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
