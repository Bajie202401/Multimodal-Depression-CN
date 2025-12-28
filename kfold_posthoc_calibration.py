import argparse
import os
import json
import math
from glob import glob
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    log_loss,
)


def safe_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def probs_to_logits(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log(1 - p)


def maybe_scores_to_probs(scores: np.ndarray) -> Tuple[np.ndarray, str]:
    # Heuristic: if scores in [0,1], treat as probability; else try to map via sigmoid
    if np.all(scores >= 0.0) and np.all(scores <= 1.0):
        return scores, "probs"
    # otherwise treat as raw logits-like scores and map with sigmoid
    return safe_sigmoid(scores), "logits_to_probs"


def optimize_temperature(labels: np.ndarray, probs: np.ndarray) -> float:
    # Convert probs -> logits for temperature scaling, then optimize scalar T by minimizing NLL on val
    logits = probs_to_logits(probs)

    def nll_with_T(T: float) -> float:
        # Avoid division by zero
        T = max(T, 1e-3)
        scaled = logits / T
        p = safe_sigmoid(scaled)
        return log_loss(labels, p, labels=[0, 1])

    # Simple 1D search over T in a log-space grid
    grid = np.logspace(-1.0, 1.0, num=41)  # 0.1 -> 10.0
    best_T, best_loss = 1.0, float("inf")
    for T in grid:
        loss = nll_with_T(T)
        if loss < best_loss:
            best_loss = loss
            best_T = T

    # local refine around best_T
    refine = np.linspace(best_T * 0.5, best_T * 1.5, num=31)
    for T in refine:
        loss = nll_with_T(T)
        if loss < best_loss:
            best_loss = loss
            best_T = T

    return float(best_T)


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    logits = probs_to_logits(probs)
    scaled = logits / max(T, 1e-3)
    return safe_sigmoid(scaled)


def sweep_threshold(labels: np.ndarray, probs: np.ndarray, metric: str = "f1_macro") -> Tuple[float, Dict[str, float]]:
    best_tau = 0.5
    best_metric = -1.0
    best_scores = {}

    taus = np.linspace(0.0, 1.0, num=2001)  # step 0.0005
    for tau in taus:
        preds = (probs >= tau).astype(int)
        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro", zero_division=0)
        f1_weighted = f1_score(labels, preds, average="weighted", zero_division=0)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        auroc = np.nan
        try:
            auroc = roc_auc_score(labels, probs)
        except Exception:
            pass

        target = f1_macro if metric == "f1_macro" else acc
        if target > best_metric:
            best_metric = target
            best_tau = float(tau)
            best_scores = {
                "accuracy": float(acc),
                "f1_macro": float(f1_macro),
                "f1_weighted": float(f1_weighted),
                "precision": float(prec),
                "recall": float(rec),
                "auroc": float(auroc) if not np.isnan(auroc) else float("nan"),
            }

    return best_tau, best_scores


def evaluate_at_threshold(labels: np.ndarray, probs: np.ndarray, tau: float) -> Dict[str, float]:
    preds = (probs >= tau).astype(int)
    scores = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
    }
    try:
        scores["auroc"] = float(roc_auc_score(labels, probs))
    except Exception:
        scores["auroc"] = float("nan")
    return scores


def plot_threshold_curve(labels: np.ndarray, probs: np.ndarray, out_path: str, title: str):
    taus = np.linspace(0.0, 1.0, num=401)
    accs, f1s = [], []
    for tau in taus:
        preds = (probs >= tau).astype(int)
        accs.append(accuracy_score(labels, preds))
        f1s.append(f1_score(labels, preds, average="macro", zero_division=0))

    plt.figure(figsize=(6, 4))
    plt.plot(taus, f1s, label="F1-Macro")
    plt.plot(taus, accs, label="Accuracy")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def process_fold(fold_dir: str, out_dir: str, metric: str = "f1_macro") -> Dict[str, Dict]:
    """Expect files: val_preds.csv, test_preds.csv with columns ['label','score']"""
    results = {}
    for split in ["val", "test"]:
        path = os.path.join(fold_dir, f"{split}_preds.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        labels = df["label"].values.astype(int)
        scores = df["score"].values.astype(float)
        probs, score_kind = maybe_scores_to_probs(scores)
        results[f"{split}_raw"] = {"labels": labels, "probs": probs, "score_kind": score_kind}

    if "val_raw" not in results or "test_raw" not in results:
        return {}

    val_labels = results["val_raw"]["labels"]
    val_probs_raw = results["val_raw"]["probs"]
    test_labels = results["test_raw"]["labels"]
    test_probs_raw = results["test_raw"]["probs"]

    # Temperature scaling on validation
    T = optimize_temperature(val_labels, val_probs_raw)
    val_probs_cal = apply_temperature(val_probs_raw, T)
    test_probs_cal = apply_temperature(test_probs_raw, T)

    # Sweep threshold on calibrated validation
    tau, val_scores = sweep_threshold(val_labels, val_probs_cal, metric=metric)

    # Evaluate on test with same tau
    test_scores = evaluate_at_threshold(test_labels, test_probs_cal, tau)

    # Plots
    fold_name = os.path.basename(fold_dir.rstrip("/"))
    plot_threshold_curve(val_labels, val_probs_cal, os.path.join(out_dir, f"{fold_name}_val_threshold_curve.png"),
                         f"{fold_name} - Val Threshold Curve (Calibrated)")

    # Save artifacts
    artifacts = {
        "temperature": T,
        "best_threshold": tau,
        "val_scores": val_scores,
        "test_scores": test_scores,
    }
    with open(os.path.join(out_dir, f"{fold_name}_calibration_summary.json"), "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2, ensure_ascii=False)

    return artifacts


def main():
    parser = argparse.ArgumentParser(description="K-fold post-hoc calibration and threshold sweeping")
    parser.add_argument("--kfold_root", type=str, default="outputs/kfold", help="Root directory containing fold_* subdirs")
    parser.add_argument("--mode", type=str, default="fusion", choices=["audio", "text", "fusion"], help="Modalities subdir filter if any")
    parser.add_argument("--metric", type=str, default="f1_macro", choices=["f1_macro", "accuracy"], help="Optimization metric for threshold")
    parser.add_argument("--out_dir", type=str, default="outputs/kfold/calibrated", help="Output directory for summaries and plots")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Support structures like outputs/kfold/fold_0_fusion/, or generic outputs/kfold/fold_0/
    pattern_candidates = [
        os.path.join(args.kfold_root, f"fold_*_{args.mode}"),
        os.path.join(args.kfold_root, f"fold_*"),
    ]
    fold_dirs: List[str] = []
    for patt in pattern_candidates:
        fold_dirs.extend(sorted([d for d in glob(patt) if os.path.isdir(d)]))
    # Deduplicate
    fold_dirs = sorted(list(dict.fromkeys(fold_dirs)))

    if not fold_dirs:
        print(f"No fold directories found under {args.kfold_root}.")
        return

    summary: Dict[str, Dict] = {}
    for fold_dir in fold_dirs:
        artifacts = process_fold(fold_dir, args.out_dir, metric=args.metric)
        if artifacts:
            summary[os.path.basename(fold_dir.rstrip("/"))] = artifacts

    # Aggregate test scores if available
    if summary:
        agg = {}
        for key in ["accuracy", "f1_macro", "f1_weighted", "precision", "recall", "auroc"]:
            vals = [v["test_scores"].get(key, float("nan")) for v in summary.values()]
            vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
            if vals:
                agg[key] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "values": vals,
                }
        with open(os.path.join(args.out_dir, f"summary_{args.mode}.json"), "w", encoding="utf-8") as f:
            json.dump({"per_fold": summary, "aggregate": agg}, f, indent=2, ensure_ascii=False)
        print(json.dumps({"aggregate_test": agg}, indent=2, ensure_ascii=False))
    else:
        print("No valid folds with val/test preds found. Ensure each fold has val_preds.csv and test_preds.csv.")


if __name__ == "__main__":
    main()



