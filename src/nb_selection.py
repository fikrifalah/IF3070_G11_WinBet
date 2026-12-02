# Selective Naive Bayes. Referensi: Langley & Sage, 1994, "Induction of Selective Bayesian Classifiers"
import numpy as np
from sklearn.metrics import roc_auc_score

from src.nb_evaluation import fit_scratch

def fold_log_odds(frame, labels, folds, config):
    parts = []
    for train_rows, valid_rows in folds:
        prep, model = fit_scratch(frame.iloc[train_rows], labels.iloc[train_rows], config)
        feature = model.feature_log_likelihood(prep.transform(frame.iloc[valid_rows]))
        pos = list(model.classes).index(1)
        neg = 1 - pos
        log_odds = feature[:, :, pos] - feature[:, :, neg]
        parts.append({
            "prior": model.log_prior[pos] - model.log_prior[neg],
            "columns": {name: log_odds[:, j] for j, name in enumerate(prep.columns)},
            "y": labels.iloc[valid_rows].to_numpy(),
        })
    return parts

def forward_selection(parts, tol=1e-4):
    names = [n for n in parts[0]["columns"] if all(n in p["columns"] for p in parts)]
    score = [np.full(len(p["y"]), p["prior"]) for p in parts]
    selected, history, best = [], [], 0.5

    while len(selected) < len(names):
        candidates = {}
        for name in names:
            if name in selected:
                continue
            aucs = [roc_auc_score(p["y"], s + p["columns"][name]) for p, s in zip(parts, score)]
            candidates[name] = np.mean(aucs)
        name = max(candidates, key=candidates.get)
        if candidates[name] - best < tol:
            break
        best = candidates[name]
        selected.append(name)
        score = [s + p["columns"][name] for p, s in zip(parts, score)]
        history.append({"step": len(selected), "feature": name, "mean_roc_auc": best})
    return selected, history


def select_features(frame, labels, folds, config, tol=1e-4):
    return forward_selection(fold_log_odds(frame, labels, folds, config), tol)
