"""Model training and prediction: LightGBM when installed, sklearn fallback on phones."""
from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .features import FEATURES

try:  # LightGBM has no ARM64 wheel; the Docker image skips it on ARM.
    import lightgbm as lgb
except Exception:  # noqa: BLE001
    lgb = None
# ZLENGINE_FORCE_SKLEARN=1 tests the phone (ARM) backend on any machine.
HAS_LIGHTGBM = lgb is not None and os.environ.get("ZLENGINE_FORCE_SKLEARN", "0") != "1"

TARGET_SPECS = {
    "up_early": {
        "label": "y_up", "mask": lambda f: f["trend"] != 1, "kind": "early",
        "prob_col": "prob_up_early", "event": "bullish Zero Lag flip within horizon",
        "desc": "Prob. of a major BUY (trend flip to +1) while trend is not already bullish.",
    },
    "down_early": {
        "label": "y_dn", "mask": lambda f: f["trend"] != -1, "kind": "early",
        "prob_col": "prob_down_early", "event": "bearish Zero Lag flip within horizon",
        "desc": "Prob. of a major SELL (trend flip to -1) while trend is not already bearish.",
    },
    "up_exhaust": {
        "label": "y_dn", "mask": lambda f: f["trend"] == 1, "kind": "exhaust",
        "prob_col": "prob_up_exhaust", "event": "bearish flip (up-trend exhaustion) within horizon",
        "desc": "Prob. that the current bullish trend exhausts (flips to -1) within horizon.",
    },
    "down_exhaust": {
        "label": "y_up", "mask": lambda f: f["trend"] == -1, "kind": "exhaust",
        "prob_col": "prob_down_exhaust", "event": "bullish flip (down-trend exhaustion) within horizon",
        "desc": "Prob. that the current bearish trend exhausts (flips to +1) within horizon.",
    },
}
TARGETS = list(TARGET_SPECS)
PROB_COLS = [TARGET_SPECS[t]["prob_col"] for t in TARGETS]


def backend_name() -> str:
    return "lightgbm" if HAS_LIGHTGBM else "sklearn_hist_gb"


def _new_model(kind: str, params: dict, n_estimators: int | None = None):
    if HAS_LIGHTGBM:
        return lgb.LGBMClassifier(
            objective="binary", n_estimators=int(n_estimators or params["n_estimators"]),
            learning_rate=float(params["learning_rate"]), num_leaves=int(params["num_leaves"]),
            min_child_samples=int(params["min_child_samples"]), subsample=float(params["subsample"]),
            subsample_freq=1, colsample_bytree=float(params["colsample"]),
            reg_lambda=float(params["reg_lambda"]), random_state=int(params["random_state"]),
            n_jobs=2, verbose=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=int(n_estimators or max(150, int(params["n_estimators"] * 0.75))),
        learning_rate=0.05, max_leaf_nodes=int(params["num_leaves"]),
        min_samples_leaf=int(params["min_child_samples"]),
        l2_regularization=float(params["reg_lambda"]),
        random_state=int(params["random_state"]),
    )


def _fit(X_tr, y_tr, X_val, y_val, params: dict):
    """Fit one model, using the validation slice for early stopping when possible."""
    model = _new_model("binary", params)
    best_iter = None
    if HAS_LIGHTGBM:
        if len(y_val) > 0 and y_val.nunique() > 1:
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            best_iter = int(getattr(model, "best_iteration_", 0) or 0) or None
        else:
            model.fit(X_tr, y_tr)
    else:
        model.fit(X_tr, y_tr)
    return model, best_iter


def _safe_auc(y, p) -> float | None:
    try:
        if len(np.unique(y)) < 2:
            return None
        return float(roc_auc_score(y, p))
    except Exception:  # noqa: BLE001
        return None


def _metrics_at(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    out = {"threshold": float(threshold)}
    if len(y_true) == 0:
        return out
    pred = prob >= threshold
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum((~pred) & (y_true == 1)))
    out["precision"] = float(tp / (tp + fp)) if (tp + fp) else None
    out["recall"] = float(tp / (tp + fn)) if (tp + fn) else None
    out["n_signals"] = int(tp + fp)
    return out


def _valid_rows(feat: pd.DataFrame) -> pd.DataFrame:
    keep = feat[FEATURES + ["y_up", "y_dn", "trend", "epoch"]].notna().all(axis=1)
    return feat[keep]


def train_strategy(frames: dict[str, pd.DataFrame], config_id: str, strategy: dict,
                   model_cfg: dict, log=print) -> tuple[dict, dict, dict, int]:
    """Train the four models for one strategy configuration on pooled symbols."""
    frames = {s: f for s, f in frames.items() if f is not None and len(f) > 0}
    if not frames:
        raise ValueError("no training data")
    labeled = []
    for s, f in frames.items():
        v = _valid_rows(f)
        if len(v):
            labeled.append(v)
    if not labeled:
        raise ValueError("no labeled rows: not enough candles after warmup")
    data = pd.concat(labeled, ignore_index=True)
    data = data.replace([np.inf, -np.inf], np.nan)

    train_frac = float(model_cfg.get("train_frac", 0.70))
    val_frac = float(model_cfg.get("val_frac", 0.15))
    epochs = np.sort(data["epoch"].to_numpy(dtype=np.int64))
    n_e = len(epochs)
    t1 = int(epochs[min(n_e - 1, max(1, int(n_e * train_frac)) - 1)])
    t2 = int(epochs[min(n_e - 1, max(2, int(n_e * (train_frac + val_frac))) - 1)])
    split = {
        "train_end": t1, "val_end": t2,
        "train_rows": int((data["epoch"] <= t1).sum()),
        "val_rows": int(((data["epoch"] > t1) & (data["epoch"] <= t2)).sum()),
        "test_rows": int((data["epoch"] > t2).sum()),
        "symbols": sorted(frames.keys()),
    }
    log(f"[{config_id}] rows={len(data)} split train<={t1} val<={t2} test>{t2} "
        f"(train={split['train_rows']} val={split['val_rows']} test={split['test_rows']})")

    holdout_models: dict = {}
    final_models: dict = {}
    best_iters: dict = {}
    metrics: dict = {}

    for target in TARGETS:
        spec = TARGET_SPECS[target]
        sub = data[spec["mask"](data) & data[spec["label"]].notna()]
        y_all = sub[spec["label"]].astype(int)
        if len(sub) < 60 or y_all.nunique() < 2:
            metrics[target] = {"event": spec["event"], "note": "insufficient data",
                               "n_rows": int(len(sub))}
            log(f"[{config_id}] {target}: skipped (rows={len(sub)})")
            continue
        tr = sub["epoch"] <= t1
        va = (sub["epoch"] > t1) & (sub["epoch"] <= t2)
        te = sub["epoch"] > t2
        if te.sum() < 20 or sub.loc[tr, spec["label"]].nunique() < 2:
            # small dataset: keep an honest holdout, fall back to train/val only
            te = va
            va = tr & False if tr.sum() > 0 else va
        X_tr, y_tr = sub.loc[tr, FEATURES], sub.loc[tr, spec["label"]].astype(int)
        X_val, y_val = sub.loc[va, FEATURES], sub.loc[va, spec["label"]].astype(int)
        X_te, y_te = sub.loc[te, FEATURES], sub.loc[te, spec["label"]].astype(int)
        if len(X_tr) < 30 or y_tr.nunique() < 2:
            metrics[target] = {"event": spec["event"], "note": "insufficient training rows",
                               "n_rows": int(len(sub))}
            continue

        try:
            m_hold, best_iter = _fit(X_tr, y_tr, X_val, y_val, model_cfg)
        except Exception as exc:  # noqa: BLE001
            metrics[target] = {"event": spec["event"], "note": f"training failed: {exc}"}
            log(f"[{config_id}] {target}: FAILED {exc}")
            continue
        probs_te = m_hold.predict_proba(X_te)[:, 1] if len(X_te) else np.array([])
        threshold = float(strategy.get("entry_threshold", 0.6) if spec["kind"] == "early"
                          else strategy.get("exhaust_threshold", 0.65))
        mt = {
            "event": spec["event"],
            "n_train": int(len(X_tr)), "n_val": int(len(X_val)), "n_test": int(len(X_te)),
            "base_rate": float(y_te.mean()) if len(y_te) else None,
            "auc": _safe_auc(y_te.to_numpy(), probs_te),
            "average_precision": float(average_precision_score(y_te, probs_te))
                if len(y_te) and y_te.nunique() > 1 else None,
            "brier": float(brier_score_loss(y_te, probs_te)) if len(y_te) else None,
        }
        mt.update(_metrics_at(y_te.to_numpy(), probs_te, threshold))
        metrics[target] = mt
        holdout_models[target] = m_hold
        best_iters[target] = best_iter
        log(f"[{config_id}] {target}: n={len(sub)} auc={mt['auc']} ap={mt['average_precision']} "
            f"base={mt['base_rate']}")

        # final model on all labeled rows (used by forward testing)
        n_final = None
        if HAS_LIGHTGBM and best_iter:
            n_final = int(max(50, best_iter * 1.1))
        try:
            m_final, _ = _fit(sub[FEATURES], y_all, sub[FEATURES].iloc[:0], y_all.iloc[:0],
                              {**model_cfg, "n_estimators": n_final or model_cfg["n_estimators"]})
            final_models[target] = m_final
        except Exception as exc:  # noqa: BLE001
            log(f"[{config_id}] {target}: final refit failed: {exc}")
            final_models[target] = m_hold

    # feature importance (LightGBM gain) from holdout models
    importance: dict = {}
    if HAS_LIGHTGBM:
        for target, m in holdout_models.items():
            try:
                g = m.booster_.feature_importance(importance_type="gain")
                tot = float(np.sum(g)) or 1.0
                importance[target] = {FEATURES[i]: round(float(g[i] / tot), 4)
                                      for i in np.argsort(g)[::-1][:12]}
            except Exception:  # noqa: BLE001
                pass

    artifact = {
        "config_id": config_id,
        "features": FEATURES,
        "backend": backend_name(),
        "created_at": int(time.time()),
        "strategy": {k: strategy[k] for k in
                     ("exec_tf", "htf_tf", "length", "mult", "horizon",
                      "entry_threshold", "exhaust_threshold") if k in strategy},
        "split": split,
        "trained_until": int(data["epoch"].max()),
        "metrics": metrics,
        "importance": importance,
        "targets": {t: {"event": TARGET_SPECS[t]["event"], "kind": TARGET_SPECS[t]["kind"],
                        "prob_col": TARGET_SPECS[t]["prob_col"]} for t in TARGETS},
        "holdout": holdout_models,
        "final": final_models,
    }
    return artifact, metrics, split, int(len(data))


def predict(artifact: dict, feat: pd.DataFrame, which: str = "final") -> pd.DataFrame:
    """Add prob_* columns to feat for every target that has a model."""
    models = artifact.get(which) or {}
    out = pd.DataFrame(index=feat.index)
    X = feat.reindex(columns=artifact["features"]).replace([np.inf, -np.inf], np.nan)
    for target in TARGETS:
        col = TARGET_SPECS[target]["prob_col"]
        m = models.get(target)
        if m is None or len(X) == 0:
            out[col] = np.nan
            continue
        try:
            out[col] = m.predict_proba(X)[:, 1]
        except Exception:  # noqa: BLE001 - e.g. sklearn version without NaN support
            out[col] = m.predict_proba(X.fillna(0.0).to_numpy())[:, 1]
    return out


def save_artifact(artifact: dict, path: str) -> None:
    joblib.dump(artifact, path, compress=3)


def load_artifact(path: str) -> dict:
    return joblib.load(path)
